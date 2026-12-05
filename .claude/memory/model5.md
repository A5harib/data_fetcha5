---
name: model5
description: Model 5, the slow trend-following paper bot on GitHub Actions (built 2026-12-04/05), rule, how it was picked, holdout result, where results live
metadata:
  type: project
---

Built 2026-12-04/05 after the review in `backend/review/report.html` showed models 1-4 losing, mostly to fees.

## Rule (`backend/model5/strategy.py`, frozen)
- Once a day at the 00:00 UTC close, for each of 7 coins (BTC, ETH, SOL, BNB, XRP, DOGE, gold=PAXG): the share of its 30/90/180-day returns that are positive.
- Weight = 1/7 × that share × min(1, 25% / 30-day yearly vol). The rest stays in cash.
- Trades a coin only if its target moved more than half a slot.
- Long-only, no leverage, 0.15% per side costs.

## How it was picked (`backend/review/trend.py`)
- 216 settings, walk-forward 2021-2025, each year picked on earlier years only. Long-only won every year. All 54 long-only settings were positive on 2019-2025 (risk-adjusted 1.16-1.75), and long/short was worse.
- 2026 held out and scored once: -8.6% vs -42.5% for holding all 7, worst drop 12% vs 48%, $0.27 fees.
- By year: 2021 +81 (hold +1998), 2022 -20 (-57), 2023 +37 (+187), 2024 +30 (+122), 2025 +10.5 (-7.5). It lags in bull years and protects in crashes. Tell the user that plainly.

## Live (fake money)
- `.github/workflows/paper-bots.yml` runs `python -m model5.run --out ../paper` hourly on GitHub Actions. No secrets: it uses the public Binance spot API.
- The first decision is at the 2026-12-06 00:00 UTC close (`START = "2026-12-05"`).
- Results go to the `paper-bots` branch: `README.md` (side-by-side table), `model5/account.json`, `model5/decisions.jsonl` (each decision with the time it was first seen, as the audit trail) and `space/` (hourly snapshots of models 1-4 from the Space).
- The hourly Space request also keeps the free Space from sleeping.
- Why not on the HF Space: no HF token with write access exists on this PC, and the user didn't sign in to HF in surf. See [[credentials-lookup]]. With a token, adding model 5 to the Space is easy.

Related: [[paper-bots]], [[model3]], [[research-findings]]
