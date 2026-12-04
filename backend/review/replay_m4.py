"""
Replay model 4 (Kronos-small forecasts, 4h holds) on hourly candles built from
the recorded 1m spot data, through model4.bot.step and model4.forecaster.

Kronos samples, so each bar uses a fixed seed: reruns give the same answer,
but another seed would give somewhat different trades.

    python -m review.replay_m4 --start 2026-11-02T19:00 --end 2026-12-04
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from forecast.data import DATA_DIR
from model4 import forecaster
from model4.bot import new_book, step
from model4.data import SYMBOLS

OUT = Path(__file__).resolve().parent / "out"


def hourly(sym: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    df = pd.read_pickle(DATA_DIR / f"{sym}_spot_1m_hist.pkl")
    df = df[(df.index >= start - pd.Timedelta(hours=forecaster.CONTEXT + 24)) & (df.index < end)]
    h = df.resample("h").agg({"open": "first", "high": "max", "low": "min", "close": "last",
                              "volume": "sum", "quote_volume": "sum"})
    return h.rename(columns={"quote_volume": "amount"})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2026-11-02T19:00")
    ap.add_argument("--end", default="2026-12-04")
    ap.add_argument("--forecasts", help="CSV from review.kronos_gpu; skips running Kronos here")
    a = ap.parse_args()
    t0, t1 = pd.Timestamp(a.start, tz="UTC"), pd.Timestamp(a.end, tz="UTC")
    H = {s: hourly(s, t0, t1) for s in SYMBOLS}
    books = {s: new_book() for s in SYMBOLS}
    first = {s: None for s in SYMBOLS}
    bars = H["BTCUSDT"].index[(H["BTCUSDT"].index >= t0) & (H["BTCUSDT"].index < t1)]
    pre = None
    if a.forecasts:
        f = pd.read_csv(a.forecasts)
        pre = {(pd.Timestamp(b), s): m for b, s, m in f[["bar", "symbol", "move_pct"]].itertuples(index=False)}
    else:
        import torch
        forecaster._load()
        torch.set_num_threads(10)  # the Space uses 2; same model and samples, just faster here
    tick = time.time()
    for k, b in enumerate(bars):
        close_time = (b + pd.Timedelta(hours=1)).isoformat()
        frames = {s: H[s].loc[:b].iloc[-forecaster.CONTEXT:] for s in SYMBOLS}
        moves = ({s: pre[(b, s)] for s in SYMBOLS if (b, s) in pre} if pre is not None
                 else forecaster.forecast(frames, seed=k))
        for s in SYMBOLS:
            price = float(H[s].loc[b, "close"])
            first[s] = first[s] or price
            step(books[s], close_time, price, moves.get(s))
        if k % 6 == 0:
            print(f"{b} {k}/{len(bars)} {time.time() - tick:.0f}s "
                  + " ".join(f"{s[:3]} {books[s]['cash']:.1f}" for s in SYMBOLS), flush=True)
    res = {}
    for s in SYMBOLS:
        bk = books[s]
        last = float(H[s].loc[bars[-1], "close"])
        tr = bk["trades"]
        res[s] = {"end_balance": round(bk["cash"], 2), "no_fee_balance": round(bk["nofee"], 2),
                  "trades": bk.get("n", 0), "right": bk["right"], "hold_balance": round(100 * last / first[s], 2),
                  "trade_list": tr}
        print(s, {k: v for k, v in res[s].items() if k != "trade_list"})
    OUT.mkdir(exist_ok=True)
    (OUT / "model4.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
