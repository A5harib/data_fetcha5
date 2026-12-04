"""
Model 5: slow trend following with risk sizing, one $100 account over 7 coins.

Why: models 1, 2 and 4 make hour-scale calls. Model 1's calls were right
51-57% of the time and roughly broke even before fees, but it traded ~14
times a day per coin at 0.12% per round trip, so fees took $40-60 of every
$100 in six weeks. Model 5 trades a few times a month.

The rule, once a day at the 00:00 UTC daily close:
  1. For each coin, count how many of its 30-, 90- and 180-day returns are
     positive. 0/3 -> hold none, 3/3 -> full slot.
  2. Size: slot = 1/7 of the account, times that share, times
     min(1, 25% / the coin's yearly swing over the last 30 days). Wild coins
     get less. What is not invested stays in USDT.
  3. Only trade a coin when its target is more than half a slot away from
     what it holds now (or it goes to zero), so small wiggles cost nothing.
Long-only, no leverage, spot-realistic. Costs: 0.15% per side (0.1% taker +
0.05% slippage).

How it was picked (review/trend.py): 216 settings, walk-forward 2021-2025,
each year's pick made only on earlier years; long-only won every year and all
54 long-only settings were positive after costs on 2019-2025. This setting had
the best 2019-2025 score. 2026 was held out and scored once:
-8.6% vs -42.5% for holding all 7 coins, worst drop 12% vs 48%.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

CFG = {"lookbacks": (30, 90, 180), "mode": "long_only", "vol_target": 0.25, "band": 0.5}
COST = 0.0015
SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT", "DOGEUSDT", "XAUUSDT"]


def target_weights(closes: pd.DataFrame, cfg: dict = CFG) -> pd.DataFrame:
    """Target weight per coin per day, known at that day's close."""
    lr = np.log(closes).diff()
    vol = lr.rolling(30, min_periods=20).std() * np.sqrt(365)
    share = sum((closes / closes.shift(L) - 1 > 0).astype(float).where(closes.shift(L).notna())
                for L in cfg["lookbacks"]) / len(cfg["lookbacks"])
    sig = share if cfg["mode"] == "long_only" else 2 * share - 1
    live = sig.notna() & vol.notna()
    n = live.sum(axis=1).replace(0, np.nan)
    size = (cfg["vol_target"] / vol).clip(upper=1.0)
    w = (sig * size).div(n, axis=0)
    return w.where(live, 0.0).fillna(0.0)


def backtest(closes: pd.DataFrame, cfg: dict = CFG, start=None, end=None, cost: float = COST,
             cash: float = 100.0, log: bool = False) -> dict:
    """
    Run the account through daily closes. Bars are dated by their open, so the
    decision on bar t fills at its close and earns bar t+1's move.
    Returns equity (value at each close), fees, turnover, trades, final
    holdings and, with log=True, every trade.
    """
    W = target_weights(closes, cfg)
    R = closes.pct_change().shift(-1).fillna(0.0)
    idx = closes.index
    m = np.ones(len(idx), bool)
    if start:
        m &= idx >= pd.Timestamp(start, tz="UTC")
    if end:
        m &= idx < pd.Timestamp(end, tz="UTC")
    cols = list(closes.columns)
    Wm, Rm, P = W[m].to_numpy(), R[m].to_numpy(), closes[m].to_numpy()
    slots = 1.0 / np.maximum(1, closes[m].notna().sum(axis=1).to_numpy())
    days = idx[m]
    held = np.zeros(len(cols))
    eq, fees, turn, trades = cash, 0.0, 0.0, 0
    curve, book = [], []
    for t in range(len(Wm)):
        tgt = Wm[t]
        move = np.abs(tgt - held) > cfg["band"] * slots[t]
        move |= (tgt == 0) & (held != 0)
        new = np.where(move, tgt, held)
        traded = np.abs(new - held)
        fee = traded.sum() * cost * eq
        if log:
            close_time = days[t] + pd.Timedelta(days=1)
            for j in np.flatnonzero(traded > 1e-12):
                book.append({"time": close_time.isoformat(), "symbol": cols[j],
                             "side": "buy" if new[j] > held[j] else "sell",
                             "usd": round(float(traded[j] * eq), 4), "price": float(P[t, j]),
                             "weight_after": round(float(new[j]), 4)})
        trades += int((traded > 1e-12).sum())
        eq -= fee
        fees += fee
        turn += traded.sum()
        curve.append(eq)   # value at this bar's close, after its trades
        r = np.nan_to_num(Rm[t])
        gross = (new * r).sum()
        eq *= 1 + gross
        held = new * (1 + r) / (1 + gross) if 1 + gross > 0 else new * 0
    s = pd.Series(curve, index=days + pd.Timedelta(days=1))
    return {"equity": s, "fees": fees, "turnover": turn, "trades": trades,
            "holdings": dict(zip(cols, (float(h) for h in held))), "log": book}
