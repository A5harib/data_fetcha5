"""
Slow trend following on daily closes, tested walk-forward with costs.

Rule family (all decided at a daily close from data up to that close, filled
at that close, held to the next):
  * signal per coin: share of lookbacks L whose L-day return is positive,
    long_only -> [0, 1], long_short -> [-1, 1] (2*share - 1)
  * size: slot (1/N coins) * signal * min(1, VOL_TARGET / 30-day yearly vol)
  * trade a coin only when its target moved more than BAND * slot from what
    it holds now (after drift), so tiny daily wiggles do not pay fees
Costs: COST per side on every dollar traded (spot taker 0.1% + 0.05% slip).

Selection is walk-forward: for each test year, the config with the best
risk-adjusted return on all earlier years is used. 2026 is the holdout: it is
scored once, with the config picked on data up to 2025-12-31.

    python -m review.trend
"""
from __future__ import annotations

import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from review import daily

COST = 0.0015
OUT = Path(__file__).resolve().parent / "out"
HOLDOUT = "2026-01-01"

GRID = {
    "lookbacks": [(20,), (50,), (100,), (20, 60, 120), (10, 20, 40, 80, 160), (30, 90, 180)],
    "mode": ["long_only", "long_short"],
    "vol_target": [0.25, 0.4, 0.6],
    "band": [0.1, 0.25, 0.5],
}


def configs():
    keys = list(GRID)
    for vals in itertools.product(*GRID.values()):
        yield dict(zip(keys, vals))


def target_weights(closes: pd.DataFrame, cfg: dict) -> pd.DataFrame:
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


def backtest(closes: pd.DataFrame, cfg: dict, start=None, end=None, cost: float = COST, cash: float = 100.0):
    """Daily equity, turnover and fees for a config. Returns a dict of series and totals."""
    W = target_weights(closes, cfg)
    R = closes.pct_change().shift(-1).fillna(0.0)   # return from this close to the next
    idx = closes.index
    m = np.ones(len(idx), bool)
    if start:
        m &= idx >= pd.Timestamp(start, tz="UTC")
    if end:
        m &= idx < pd.Timestamp(end, tz="UTC")
    W, R = W[m].to_numpy(), R[m].to_numpy()
    slots = 1.0 / np.maximum(1, closes[m].notna().sum(axis=1).to_numpy())
    n_assets = closes.shape[1]
    held = np.zeros(n_assets)
    eq, fees, turn, trades = cash, 0.0, 0.0, 0
    curve = []
    for t in range(len(W)):
        slot = slots[t]
        tgt = W[t]
        move = np.abs(tgt - held) > cfg["band"] * slot
        move |= (tgt == 0) & (held != 0)        # always close fully
        new = np.where(move, tgt, held)
        traded = np.abs(new - held).sum()
        trades += int(move.sum() - ((tgt == 0) & (held == 0) & move).sum())
        fee = traded * cost * eq
        eq -= fee
        fees += fee
        turn += traded
        r = np.nan_to_num(R[t])
        gross = (new * r).sum()
        eq *= 1 + gross
        # drift: each position's share of equity after the day's move
        held = new * (1 + r) / (1 + gross) if 1 + gross > 0 else new * 0
        curve.append(eq)
    s = pd.Series(curve, index=idx[m] + pd.Timedelta(days=1))  # value at the next close
    return {"equity": s, "fees": fees, "turnover": turn, "trades": trades}


def score(eq: pd.Series) -> dict:
    r = eq.pct_change().dropna()
    yrs = max(len(r) / 365, 1e-9)
    total = eq.iloc[-1] / eq.iloc[0]
    dd = (eq / eq.cummax() - 1).min()
    sharpe = r.mean() / r.std() * np.sqrt(365) if r.std() > 0 else 0.0
    return {"total_pct": 100 * (total - 1), "cagr_pct": 100 * (total ** (1 / yrs) - 1),
            "max_dd_pct": 100 * dd, "sharpe": sharpe}


def hold(closes: pd.DataFrame, start, end) -> pd.Series:
    c = closes[(closes.index >= pd.Timestamp(start, tz="UTC")) & (closes.index < pd.Timestamp(end, tz="UTC"))]
    rel = c / c.bfill().iloc[0]
    return 100 * rel.mean(axis=1, skipna=True)


def walk_forward(closes: pd.DataFrame, years=range(2021, 2026), first="2019-01-01"):
    """Pick on [first, Y), test on Y. Returns per-year rows and the chained OOS equity."""
    cfgs = list(configs())
    rows, chain = [], []
    for y in years:
        best, best_s = None, -np.inf
        for c in cfgs:
            s = score(backtest(closes, c, first, f"{y}-01-01")["equity"])["sharpe"]
            if s > best_s:
                best, best_s = c, s
        bt = backtest(closes, best, f"{y}-01-01", f"{y + 1}-01-01")
        sc = score(bt["equity"])
        h = score(hold(closes, f"{y}-01-01", f"{y + 1}-01-01"))
        rows.append({"year": y, "config": best, "in_sample_sharpe": round(best_s, 2), **{k: round(v, 1) for k, v in sc.items()},
                     "fees": round(bt["fees"], 2), "hold_total_pct": round(h["total_pct"], 1), "hold_max_dd_pct": round(h["max_dd_pct"], 1)})
        chain.append(bt["equity"].pct_change().fillna(bt["equity"].iloc[0] / 100 - 1))
        print(rows[-1], flush=True)
    r = pd.concat(chain)
    return rows, 100 * (1 + r).cumprod()


def robustness(closes: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    """Every config's result on one window, to see whether the winner is a lone spike."""
    out = []
    for c in configs():
        bt = backtest(closes, c, start, end)
        out.append({**{k: str(v) for k, v in c.items()}, **{k: round(v, 2) for k, v in score(bt["equity"]).items()},
                    "fees": round(bt["fees"], 2), "trades": bt["trades"]})
    return pd.DataFrame(out)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    C = daily.closes()
    rows, chain = walk_forward(C)
    allin = robustness(C, "2019-01-01", HOLDOUT)
    allin.to_csv(OUT / "trend_grid_2019_2025.csv", index=False)
    print(allin.sort_values("sharpe", ascending=False).head(15).to_string())
    print("median sharpe over grid", allin.sharpe.median(), "share > 1:", (allin.sharpe > 1).mean())
    (OUT / "trend_walkforward.json").write_text(json.dumps({"years": rows, "chain": {str(k.date()): round(v, 2) for k, v in chain.items()}}, default=str))
