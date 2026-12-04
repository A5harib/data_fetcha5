"""
Daily spot candles (open, high, low, close, volume) for the 7 coins from 2018,
from Binance's public spot API. Gold is PAXGUSDT. Bars are dated by their open
(UTC) and only closed bars are kept.

    python -m review.daily        # writes data/daily_ohlcv.pkl
"""
from __future__ import annotations

import json
import time
import urllib.request

import pandas as pd

from forecast.data import DATA_DIR, SPOT, SPOT_SYMBOL

SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT", "XRPUSDT", "DOGEUSDT", "XAUUSDT"]
PATH = DATA_DIR / "daily_ohlcv.pkl"


def _get(url: str) -> list:
    for i in range(5):
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                return json.loads(r.read())
        except Exception:
            if i == 4:
                raise
            time.sleep(2 * (i + 1))
    return []


def fetch(sym: str, start: str = "2018-01-01") -> pd.DataFrame:
    rows, t = [], int(pd.Timestamp(start, tz="UTC").timestamp() * 1000)
    while True:
        page = _get(f"{SPOT}/api/v3/klines?symbol={SPOT_SYMBOL.get(sym, sym)}&interval=1d&limit=1000&startTime={t}")
        rows += page
        if len(page) < 1000:
            break
        t = int(page[-1][0]) + 1
    now = int(time.time() * 1000)
    rows = [r for r in rows if int(r[6]) < now]
    idx = pd.to_datetime([int(r[0]) for r in rows], unit="ms", utc=True)
    return pd.DataFrame([[float(x) for x in r[1:6]] + [float(r[7])] for r in rows], index=idx,
                        columns=["open", "high", "low", "close", "volume", "quote_volume"])


def build() -> dict[str, pd.DataFrame]:
    data = {s: fetch(s) for s in SYMBOLS}
    pd.to_pickle(data, PATH)
    return data


def load() -> dict[str, pd.DataFrame]:
    return pd.read_pickle(PATH)


def closes(data: dict[str, pd.DataFrame] | None = None) -> pd.DataFrame:
    data = data or load()
    return pd.DataFrame({s: d["close"] for s, d in data.items()}).sort_index()


if __name__ == "__main__":
    for s, d in build().items():
        print(s, len(d), d.index[0].date(), d.index[-1].date())
