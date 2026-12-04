"""
Model 5 live paper bot, built to run from a scheduler (GitHub Actions, hourly).

Each run:
  1. Reads closed daily candles for the 7 coins from Binance's public spot API.
  2. Runs the frozen rule (model5.strategy) from START to the latest close.
     The account is a pure function of public prices and frozen code, so a
     missed run loses nothing. Every new decision is appended to
     decisions.jsonl with the time this run saw it, as an audit trail that it
     was decided live, not fitted afterwards.
  3. Snapshots the old bots' public numbers on the HF Space (models 1-4) so
     both sides are compared on one page. The request also keeps the free
     Space from going to sleep, which had been stopping the old bots.

    python -m model5.run --out ../paper
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from model5.strategy import CFG, COST, SYMBOLS, backtest

START = "2026-12-05"   # first decision: the daily close at 2026-12-06 00:00 UTC
SPOT = "https://data-api.binance.vision"
SPOT_SYMBOL = {"XAUUSDT": "PAXGUSDT"}
SPACE = "https://a5harib-a5stocks-backend.hf.space"
NAMES = {"BTCUSDT": "BTC", "ETHUSDT": "ETH", "SOLUSDT": "SOL", "BNBUSDT": "BNB",
         "XRPUSDT": "XRP", "DOGEUSDT": "DOGE", "XAUUSDT": "Gold"}


def _get(url: str, timeout: int = 30):
    for i in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "paper-bot-check"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read())
        except Exception:
            if i == 3:
                raise
            time.sleep(3 * (i + 1))


def candles(days: int = 400) -> tuple[pd.DataFrame, dict]:
    """Closed daily closes per coin, and each coin's current price."""
    now = int(time.time() * 1000)
    cols, live = {}, {}
    for s in SYMBOLS:
        rows = _get(f"{SPOT}/api/v3/klines?symbol={SPOT_SYMBOL.get(s, s)}&interval=1d&limit={days}")
        live[s] = float(rows[-1][4])
        rows = [r for r in rows if int(r[6]) < now]
        cols[s] = pd.Series([float(r[4]) for r in rows], index=pd.to_datetime([int(r[0]) for r in rows], unit="ms", utc=True))
    return pd.DataFrame(cols).sort_index(), live


def space_snapshot() -> dict:
    out = {}
    for name, path in (("model1", "/api/paper"), ("model2", "/api/model2"), ("model3", "/api/model3"), ("model4", "/api/model4")):
        try:
            out[name] = _get(SPACE + path, timeout=90)
        except Exception as e:  # asleep or restarting: the next hour retries
            out[name] = {"error": f"{type(e).__name__}"}
    return out


def old_balances(snap: dict) -> dict:
    """One total per old model, in dollars, from the Space's JSON."""
    out = {}
    m1 = snap.get("model1") or {}
    if isinstance(m1, dict) and "error" not in m1 and m1:
        out["model1"] = {"value": round(sum(v["cash"] for v in m1.values()), 2), "start": 100.0 * len(m1),
                         "trades": sum(v["trades"] for v in m1.values()), "right": sum(v["right"] for v in m1.values())}
    m2 = snap.get("model2") or {}
    if isinstance(m2, dict) and "error" not in m2:
        v = [x for x in m2.values() if x]
        if v:
            out["model2"] = {"value": round(sum(x["cash"] for x in v), 2), "start": 100.0 * len(v),
                             "trades": sum(x["trades"] for x in v), "right": sum(x["right"] for x in v)}
    m3 = snap.get("model3") or {}
    if isinstance(m3, dict) and "value" in m3:
        out["model3"] = {"value": round(m3["value"], 2), "start": m3["start_cash"], "trades": m3["trades"]}
    m4 = snap.get("model4") or {}
    if isinstance(m4, dict) and "total" in m4:
        out["model4"] = {"value": round(m4["total"], 2), "start": m4["start_cash"], "trades": m4["trades"], "right": m4["right"]}
    return out


def account(closes: pd.DataFrame, live: dict) -> dict:
    now = datetime.now(timezone.utc)
    started = pd.Timestamp(START, tz="UTC")
    if closes.index[-1] < started:
        return {"start": START, "value": 100.0, "value_at_close": 100.0, "fees": 0.0, "trades": 0,
                "holdings": {}, "log": [], "equity": {}, "last_close": None, "hold_all": 100.0}
    bt = backtest(closes, CFG, start=START, log=True)
    eq = bt["equity"]
    last = closes.iloc[-1]
    held = bt["holdings"]
    drift = sum(w * (live[s] / last[s] - 1) for s, w in held.items() if w)
    sub = closes[closes.index >= started]
    hold_all = 100 * float((pd.Series(live) / sub.iloc[0]).mean())
    return {"start": START, "value": round(float(eq.iloc[-1]) * (1 + drift), 4),
            "value_at_close": round(float(eq.iloc[-1]), 4), "fees": round(bt["fees"], 4), "trades": bt["trades"],
            "holdings": {s: round(w, 4) for s, w in held.items() if w > 1e-9}, "log": bt["log"],
            "equity": {str(k): round(float(v), 4) for k, v in eq.items()},
            "last_close": str(eq.index[-1]), "hold_all": round(hold_all, 4), "as_of": now.isoformat()}


def readme(acct: dict, old: dict, snap_time: str) -> str:
    lines = ["# Paper bots: live comparison", "",
             f"Updated {snap_time[:16].replace('T', ' ')} UTC by `.github/workflows/paper-bots.yml`. Fake money only.", "",
             "| Bot | Started with | Now | Change | Trades |", "|---|---|---|---|---|"]
    lines.append(f"| **Model 5** (slow trend, 7 coins, GitHub Actions) | $100.00 | ${acct['value']:.2f} | "
                 f"{acct['value'] - 100:+.2f} | {acct['trades']} |")
    lines.append(f"| Just holding all 7 coins since {START} | $100.00 | ${acct['hold_all']:.2f} | {acct['hold_all'] - 100:+.2f} | 0 |")
    for k, label in (("model1", "Model 1 (60-min snap-back, 7 coins)"), ("model2", "Model 2 (self-learning, BTC + gold)"),
                     ("model3", "Model 3 (weekly trend rotation)"), ("model4", "Model 4 (Kronos 4h forecasts, 7 coins)")):
        o = old.get(k)
        if o:
            right = f", {o['right']} right" if "right" in o else ""
            lines.append(f"| {label} | ${o['start']:.2f} | ${o['value']:.2f} | {o['value'] - o['start']:+.2f} | {o['trades']}{right} |")
        else:
            lines.append(f"| {label} | - | not reachable this hour | - | - |")
    lines += ["", "Model 5 holds now: " + (", ".join(f"{NAMES[s]} {100 * w:.1f}%" for s, w in acct["holdings"].items()) or "all cash (USDT)"),
              "", f"Costs charged: {100 * COST:.2f}% per side. Fees paid so far: ${acct['fees']:.2f}.",
              "", "The old bots restarted from $100 on 2026-12-04 16:16 UTC when the Space woke up. "
              "See `backend/review/report.html` on main for how all of them did before that."]
    return "\n".join(lines) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="paper")
    a = ap.parse_args()
    out = Path(a.out)
    (out / "model5").mkdir(parents=True, exist_ok=True)
    (out / "space").mkdir(parents=True, exist_ok=True)
    closes, live = candles()
    acct = account(closes, live)
    dec_p = out / "model5" / "decisions.jsonl"
    seen = set()
    if dec_p.exists():
        seen = {json.dumps({k: v for k, v in json.loads(l).items() if k != "seen_at"}, sort_keys=True)
                for l in dec_p.read_text().splitlines() if l.strip()}
    now = datetime.now(timezone.utc).isoformat()
    with dec_p.open("a") as fh:
        for t in acct["log"]:
            key = json.dumps(t, sort_keys=True)
            if key not in seen:
                fh.write(json.dumps({**t, "seen_at": now}) + "\n")
    (out / "model5" / "account.json").write_text(json.dumps({k: v for k, v in acct.items() if k != "log"}, indent=1))
    snap = space_snapshot()
    (out / "space" / "latest.json").write_text(json.dumps(snap, indent=1))
    old = old_balances(snap)
    with (out / "space" / "history.jsonl").open("a") as fh:
        fh.write(json.dumps({"at": now, "model5": acct["value"], "hold_all": acct["hold_all"], **{k: v["value"] for k, v in old.items()}}) + "\n")
    (out / "README.md").write_text(readme(acct, old, now))
    print(f"model 5 ${acct['value']:.2f} (hold ${acct['hold_all']:.2f}); old: {old}")


if __name__ == "__main__":
    main()
