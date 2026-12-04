"""
Kronos-small forecasts for every hourly close in review/out/hourly_candles.csv.gz,
on a GPU (Colab). Same model, context (400), horizon (4h), sampling (T=1,
top_p=0.9) and 8 samples as model4/forecaster.py. Forecasts do not depend on
the bot's positions, so many hours are batched together; replay_m4 then runs
the trading rule over them.

    python -m review.kronos_gpu --out review/out/kronos_forecasts.csv
"""
from __future__ import annotations

import argparse
import time

import pandas as pd
import torch

from model4 import forecaster as F
from model4.kronos import Kronos, KronosPredictor, KronosTokenizer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candles", default="review/out/hourly_candles.csv.gz")
    ap.add_argument("--start", default="2026-11-02T19:00")
    ap.add_argument("--out", default="review/out/kronos_forecasts.csv")
    ap.add_argument("--batch", type=int, default=24)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    H = pd.read_csv(a.candles, index_col=[0, 1], parse_dates=[1])
    syms = list(dict.fromkeys(H.index.get_level_values(0)))
    frames = {s: H.loc[s] for s in syms}
    tok = KronosTokenizer.from_pretrained(F.TOKENIZER)
    model = Kronos.from_pretrained(F.MODEL)
    tok.eval(), model.eval()
    pred = KronosPredictor(model, tok, device=dev, max_context=512)
    t0 = pd.Timestamp(a.start, tz="UTC")
    bars = [b for b in frames["BTCUSDT"].index if b >= t0]
    rows, tick = [], time.time()
    jobs = [(b, s) for b in bars for s in syms]
    for k in range(0, len(jobs), a.batch * len(syms)):
        chunk = jobs[k:k + a.batch * len(syms)]
        dfs, xs, ys = [], [], []
        for b, s in chunk:
            df = frames[s].loc[:b].iloc[-F.CONTEXT:]
            dfs.append(df.reset_index(drop=True)[["open", "high", "low", "close", "volume", "amount"]])
            xs.append(pd.Series(df.index))
            ys.append(pd.Series(pd.date_range(b + pd.Timedelta(hours=1), periods=F.HORIZON, freq="h")))
        torch.manual_seed(k)
        with torch.no_grad():
            out = pred.predict_batch(dfs, xs, ys, pred_len=F.HORIZON, T=1.0, top_p=0.9,
                                     sample_count=F.SAMPLES, verbose=False)
        for (b, s), df, pr in zip(chunk, dfs, out):
            rows.append({"bar": b.isoformat(), "symbol": s,
                         "move_pct": float(100 * (pr["close"].iloc[-1] / df["close"].iloc[-1] - 1))})
        print(f"{len(rows)}/{len(jobs)} {time.time() - tick:.0f}s", flush=True)
    pd.DataFrame(rows).to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
