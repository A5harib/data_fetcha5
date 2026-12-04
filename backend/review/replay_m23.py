"""
Replay model 2 (self-learning BTC/gold) and model 3 (weekly trend rotation)
on recorded spot prices, through their own code paths.

model 2: start from the shipped seed (models/model2/{SYM}.json), catch up to
         the live start, open the $100 account there, keep going to the end.
model 3: model3.strategy.backtest on daily closes built from the same 1m data.

    python -m review.replay_m23
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from forecast.data import DATA_DIR
from model2.agent import Agent, advance, features

OUT = Path(__file__).resolve().parent / "out"
SEED = Path(__file__).resolve().parent.parent / "models" / "model2"
M2_START = "2026-10-19T16:45"
M3_START = "2026-10-28"
END = "2026-12-04"


def model2(sym: str) -> dict:
    df = pd.read_pickle(DATA_DIR / f"{sym}_spot_1m_hist.pkl")
    df = df[(df.index >= pd.Timestamp("2026-08-01", tz="UTC")) & (df.index < pd.Timestamp(END, tz="UTC"))]
    agent = Agent.from_dict(json.loads((SEED / f"{sym}.json").read_text()))
    X = features(df, sym)
    t0 = pd.Timestamp(M2_START, tz="UTC")
    pre = df.index < t0
    advance(agent, df[pre], X[pre])
    agent.start_real(100.0, M2_START)
    advance(agent, df, X)
    r = agent.real
    tr = r["trades"]
    px = df["close"][df.index >= t0]
    return {"symbol": sym, "end_balance": round(r["cash"], 2), "no_fee_balance": round(r["cash_no_fees"], 2),
            "trades": len(tr), "right": sum(t["right"] for t in tr),
            "open_position": r["position"] is not None,
            "hold_balance": round(100 * px.iloc[-1] / px.iloc[0], 2),
            "levels_live": {str(q): L.get("live") for q, L in agent.levels.items()},
            "trade_list": tr}


def model3() -> dict:
    from model3 import strategy as s3
    closes = {}
    for sym in s3.SYMBOLS:
        df = pd.read_pickle(DATA_DIR / f"{sym}_spot_1m_hist.pkl")["close"]
        df = df[(df.index >= pd.Timestamp("2026-05-01", tz="UTC")) & (df.index < pd.Timestamp(END, tz="UTC"))]
        closes[sym] = df.resample("D").last()  # bar dated by its open, like the live data
    closes = pd.DataFrame(closes)
    books = s3.backtest(closes, start=M3_START)
    eq = s3.equity(books)
    trades = sorted((t for b in books for t in b.trades), key=lambda t: t["day"])
    px = closes[closes.index >= pd.Timestamp(M3_START, tz="UTC")]
    hold_btc = 100 * px["BTCUSDT"].iloc[-1] / px["BTCUSDT"].iloc[0]
    hold_all = 100 * (px.iloc[-1] / px.iloc[0]).mean()
    return {"end_value": round(float(eq.iloc[-1]), 2),
            "max_drawdown_pct": round(100 * float((eq / eq.cummax().clip(lower=100) - 1).min()), 2),
            "fees_paid": round(sum(b.fees_paid for b in books), 2), "trades": len(trades),
            "hold_btc": round(hold_btc, 2), "hold_all": round(hold_all, 2),
            "equity": {str(k.date()): round(float(v), 2) for k, v in eq.items()}, "trade_list": trades}


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    out = {"model3": model3()}
    print("model3", {k: v for k, v in out["model3"].items() if k not in ("equity", "trade_list")})
    for sym in ("BTCUSDT", "XAUUSDT"):
        out[f"model2_{sym}"] = model2(sym)
        print("model2", {k: v for k, v in out[f"model2_{sym}"].items() if k != "trade_list"})
    (OUT / "model23.json").write_text(json.dumps(out, default=str, indent=1))
