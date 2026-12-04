"""
Replay the deployed paper bots on recorded Binance spot prices.

The live bots on the Space keep their trade history in a private dataset. When
that is out of reach, this rebuilds what each bot did (or would have done if
it had kept running) by feeding the same 1-minute spot bars through the same
code path:

  model 1  forecast.direction.DirectionModel on forecast.features, enter at the
           close of the signal bar, exit 60 bars later, 0.06% a side
  model 3  model3.strategy.backtest on daily closes (it is a daily rule)

Data: data/{SYM}_spot_1m_hist.pkl from `python -m model2.data --symbol SYM`.

    python -m review.replay --start 2026-10-19T16:25 --end 2026-12-04
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from forecast.data import DATA_DIR
from forecast.direction import DirectionModel
from forecast.features import build_features

SYMBOLS = ["BTCUSDT", "XAUUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT", "DOGEUSDT"]
FEE = 0.0006
OUT = Path(__file__).resolve().parent / "out"
MODEL_DIR = Path(__file__).resolve().parent.parent / "models" / "forecast"


def spot(sym: str, start: str, end: str, warm_days: int = 3) -> pd.DataFrame:
    df = pd.read_pickle(DATA_DIR / f"{sym}_spot_1m_hist.pkl")
    t0 = pd.Timestamp(start, tz="UTC") - pd.Timedelta(days=warm_days)
    return df[(df.index >= t0) & (df.index < pd.Timestamp(end, tz="UTC"))]


def model1_calls(sym: str, df: pd.DataFrame) -> pd.Series:
    d = MODEL_DIR / f"{sym}_60m"
    meta = json.loads((d / "meta.json").read_text())
    dm = DirectionModel.from_json((d / "dir.json").read_text())
    X = build_features(df, sym)[meta["features"]]
    c = dm.call(X)
    c[X.isna().any(axis=1).to_numpy()] = 0.0  # live raises and skips the bar
    return pd.Series(c, index=df.index)


@dataclass
class Run:
    sym: str
    start: pd.Timestamp
    end: pd.Timestamp
    cash: float = 100.0
    nofee: float = 100.0
    fees: float = 0.0
    trades: list = field(default_factory=list)
    curve: list = field(default_factory=list)   # (time, marked balance) every bar


def simulate_model1(sym: str, df: pd.DataFrame, calls: pd.Series, start: str, end: str,
                    horizon: int = 60, fee: float = FEE) -> Run:
    """The paper.run loop, bar by bar: close a due trade, then (same bar) open on a call."""
    t0, t1 = pd.Timestamp(start, tz="UTC"), pd.Timestamp(end, tz="UTC")
    run = Run(sym, t0, t1)
    idx = df.index
    close = df["close"].to_numpy(float)
    call = calls.reindex(idx).fillna(0).to_numpy()
    pos = None
    live = np.flatnonzero((idx >= t0) & (idx < t1))
    for i in live:
        t = idx[i]
        if pos and t >= pos["exit_bar"]:
            g = pos["side"] * (close[i] / pos["entry"] - 1)
            before = run.cash
            run.cash *= (1 - fee) * (1 + g) * (1 - fee)
            run.fees += before * fee + before * (1 + g) * (1 - fee) * fee
            run.nofee *= 1 + g
            run.trades.append({"entry_time": pos["t"], "exit_time": t, "side": pos["side"],
                               "entry": pos["entry"], "exit": close[i], "gross": g, "cash": run.cash})
            pos = None
        if pos is None and call[i] != 0:
            pos = {"side": int(call[i]), "entry": close[i], "t": t, "exit_bar": t + pd.Timedelta(minutes=horizon)}
        if pos:
            g = pos["side"] * (close[i] / pos["entry"] - 1)
            run.curve.append((t, run.cash * (1 - fee) * (1 + g) * (1 - fee)))
        else:
            run.curve.append((t, run.cash))
    return run


def stats(run: Run, df: pd.DataFrame) -> dict:
    tr = pd.DataFrame(run.trades)
    curve = pd.Series([v for _, v in run.curve], index=[t for t, _ in run.curve])
    px = df["close"][(df.index >= run.start) & (df.index < run.end)]
    hold = 100 * (px.iloc[-1] / px.iloc[0])
    n = len(tr)
    out = {
        "symbol": run.sym, "from": str(px.index[0]), "to": str(px.index[-1]),
        "end_balance": round(run.cash, 2), "return_pct": round(run.cash - 100, 2),
        "no_fee_balance": round(run.nofee, 2), "fees_paid": round(run.fees, 2),
        "trades": n, "right": int((tr["gross"] > 0).sum()) if n else 0,
        "win_rate_pct": round(100 * (tr["gross"] > 0).mean(), 1) if n else None,
        "avg_win_pct": round(100 * tr.loc[tr.gross > 0, "gross"].mean(), 3) if n else None,
        "avg_loss_pct": round(100 * tr.loc[tr.gross <= 0, "gross"].mean(), 3) if n else None,
        "avg_trade_pct": round(100 * tr["gross"].mean(), 4) if n else None,
        "max_drawdown_pct": round(100 * (curve / curve.cummax() - 1).min(), 2),
        "hold_balance": round(hold, 2), "hold_return_pct": round(hold - 100, 2),
        "hold_max_drawdown_pct": round(100 * (px / px.cummax() - 1).min(), 2),
        "longs": int((tr["side"] > 0).sum()) if n else 0, "shorts": int((tr["side"] < 0).sum()) if n else 0,
    }
    if n:
        out["long_win_rate_pct"] = round(100 * (tr.loc[tr.side > 0, "gross"] > 0).mean(), 1) if out["longs"] else None
        out["short_win_rate_pct"] = round(100 * (tr.loc[tr.side < 0, "gross"] > 0).mean(), 1) if out["shorts"] else None
    return out


def daily_curve(run: Run) -> pd.Series:
    s = pd.Series([v for _, v in run.curve], index=[t for t, _ in run.curve])
    return s.resample("D").last()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2026-10-19T16:25")
    ap.add_argument("--end", default="2026-12-04")
    ap.add_argument("--symbols", default=",".join(SYMBOLS))
    ap.add_argument("--tag", default="since_oct19")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    rows, curves, trades = [], {}, []
    for sym in a.symbols.split(","):
        df = spot(sym, a.start, a.end)
        calls = model1_calls(sym, df)
        run = simulate_model1(sym, df, calls, a.start, a.end)
        st = stats(run, df)
        rows.append(st)
        curves[sym] = daily_curve(run)
        trades += [{**t, "symbol": sym} for t in run.trades]
        print(json.dumps(st))
    pd.DataFrame(rows).to_csv(OUT / f"model1_{a.tag}.csv", index=False)
    pd.DataFrame(curves).to_csv(OUT / f"model1_{a.tag}_daily.csv")
    pd.DataFrame(trades).to_csv(OUT / f"model1_{a.tag}_trades.csv", index=False)


if __name__ == "__main__":
    main()
