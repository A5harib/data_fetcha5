"""
Build review/report.html from the replay and backtest outputs in review/out.

    python -m review.report
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from html import escape
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
NAMES = {"BTCUSDT": "BTC", "XAUUSDT": "Gold (PAXG)", "ETHUSDT": "ETH", "SOLUSDT": "SOL", "BNBUSDT": "BNB",
         "XRPUSDT": "XRP", "DOGEUSDT": "DOGE"}


def money(x):
    return f"${x:,.2f}"


def chg(x, base=100.0):
    d = x - base
    cls = "up" if d >= 0 else "dn"
    return f"<span class={cls}>{d:+.1f}%</span>" if base == 100 else f"<span class={cls}>{d:+,.2f}</span>"


def pct(x, digits=1):
    return "–" if x is None or (isinstance(x, float) and pd.isna(x)) else f"{x:.{digits}f}%"


def dd_from_cash(cash: list[float]) -> float:
    s = pd.Series([100.0] + list(cash))
    return float(100 * (s / s.cummax() - 1).min())


def svg_lines(series: dict[str, pd.Series], height=240, width=720, colors=None, label_last=True) -> str:
    """Small multi-line chart, inline SVG, values in $ on a shared axis."""
    allv = pd.concat(series.values())
    lo, hi = float(allv.min()), float(allv.max())
    pad = (hi - lo) * 0.08 or 1
    lo, hi = lo - pad, hi + pad
    t0 = min(s.index[0] for s in series.values())
    t1 = max(s.index[-1] for s in series.values())
    span = (t1 - t0).total_seconds() or 1
    L, R, T, B = 48, 120 if label_last else 12, 10, 26

    def X(t):
        return L + (width - L - R) * (t - t0).total_seconds() / span

    def Y(v):
        return T + (height - T - B) * (1 - (v - lo) / (hi - lo))

    parts = [f'<svg viewBox="0 0 {width} {height}" role="img" class=chart>']
    for k in range(5):
        v = lo + (hi - lo) * k / 4
        parts.append(f'<line x1={L} x2={width - R} y1={Y(v):.1f} y2={Y(v):.1f} class=grid />'
                     f'<text x={L - 6} y={Y(v) + 4:.1f} class=ax text-anchor=end>${v:,.0f}</text>')
    if lo < 100 < hi:
        parts.append(f'<line x1={L} x2={width - R} y1={Y(100):.1f} y2={Y(100):.1f} class=base />')
    for k in range(4):
        t = t0 + (t1 - t0) * k / 3
        parts.append(f'<text x={X(t):.1f} y={height - 8} class=ax text-anchor=middle>{t:%b %d}</text>')
    labels = []
    for i, (name, s) in enumerate(series.items()):
        c = (colors or {}).get(name, f"var(--c{i % 8})")
        pts = " ".join(f"{X(t):.1f},{Y(v):.1f}" for t, v in s.items())
        dash = ' stroke-dasharray="5 4"' if "hold" in name.lower() else ""
        parts.append(f'<polyline points="{pts}" fill=none stroke="{c}" stroke-width=2{dash} />')
        if label_last:
            labels.append([Y(s.iloc[-1]), f'{escape(name)} {money(s.iloc[-1])}', c])
    labels.sort()
    for j in range(1, len(labels)):
        labels[j][0] = max(labels[j][0], labels[j - 1][0] + 13)
    for y, txt, c in labels:
        parts.append(f'<text x={width - R + 6} y={y + 4:.1f} class=lbl fill="{c}">{txt}</text>')
    parts.append("</svg>")
    return "".join(parts)


def build():
    m1 = pd.read_csv(OUT / "model1_since_oct19.csv")
    m1w = pd.read_csv(OUT / "model1_run14d.csv")
    m1d = pd.read_csv(OUT / "model1_since_oct19_daily.csv", index_col=0, parse_dates=True)
    m1t = pd.read_csv(OUT / "model1_since_oct19_trades.csv")
    m23 = json.loads((OUT / "model23.json").read_text())
    m4 = json.loads((OUT / "model4.json").read_text()) if (OUT / "model4.json").exists() else None
    wf = json.loads((OUT / "trend_walkforward.json").read_text())
    ho = json.loads((OUT / "model5_holdout.json").read_text())
    grid = pd.read_csv(OUT / "trend_grid_2019_2025.csv")

    # ------------------------------------------------ model 1 table
    rows = []
    for r in m1.itertuples():
        rows.append(f"<tr><td>{NAMES[r.symbol]}</td><td>{money(r.end_balance)}</td><td>{chg(r.end_balance)}</td>"
                    f"<td>{r.trades}</td><td>{pct(r.win_rate_pct)}</td><td>{pct(r.max_drawdown_pct)}</td>"
                    f"<td>{money(r.fees_paid)}</td><td>{money(r.no_fee_balance)}</td>"
                    f"<td>{money(r.hold_balance)}</td><td>{pct(r.hold_max_drawdown_pct)}</td></tr>")
    tot = m1[["end_balance", "no_fee_balance", "fees_paid", "hold_balance"]].sum()
    n_tr, n_right = int(m1.trades.sum()), int(m1.right.sum())
    rows.append(f"<tr class=tot><td>All 7</td><td>{money(tot.end_balance)}</td><td>{chg(tot.end_balance / 7)}</td>"
                f"<td>{n_tr}</td><td>{pct(100 * n_right / n_tr)}</td><td></td><td>{money(tot.fees_paid)}</td>"
                f"<td>{money(tot.no_fee_balance)}</td><td>{money(tot.hold_balance)}</td><td></td></tr>")
    m1_table = "".join(rows)
    w_rows = "".join(f"<tr><td>{NAMES[r.symbol]}</td><td>{money(r.end_balance)}</td><td>{r.trades}</td><td>{pct(r.win_rate_pct)}</td>"
                     f"<td>{money(r.no_fee_balance)}</td><td>{money(r.hold_balance)}</td></tr>" for r in m1w.itertuples())

    avg_win = 100 * m1t.loc[m1t.gross > 0, "gross"].mean()
    avg_loss = 100 * m1t.loc[m1t.gross <= 0, "gross"].mean()
    avg_all = 100 * m1t.gross.mean()
    longs, shorts = m1t[m1t.side > 0], m1t[m1t.side < 0]
    days = (pd.Timestamp("2026-12-04", tz="UTC") - pd.Timestamp("2026-10-19T16:25", tz="UTC")).days
    per_day = n_tr / 7 / days

    m1_chart = svg_lines({**{NAMES[c].split(" ")[0]: m1d[c].dropna() for c in ["BTCUSDT", "ETHUSDT", "XRPUSDT", "XAUUSDT"]}})

    # ------------------------------------------------ models 2, 3, 4 table
    other = []
    for sym in ("BTCUSDT", "XAUUSDT"):
        d = m23[f"model2_{sym}"]
        tr = d["trade_list"]
        fees = sum(t.get("cash", 0) for t in [])  # filled below
        cash_before = [100.0] + [t["cash"] for t in tr][:-1]
        fees = sum(c * 0.0006 * (1 + (1 + t["move_pct"] / 100) * (1 - 0.0006)) for c, t in zip(cash_before, tr))
        other.append(("Model 2", NAMES[sym], "Oct 19", d["end_balance"], len(tr), 100 * d["right"] / max(1, len(tr)),
                      dd_from_cash([t["cash"] for t in tr]), fees, d["no_fee_balance"], d["hold_balance"]))
    m3 = m23["model3"]
    eq3 = pd.Series(m3["equity"])
    other.append(("Model 3", "7-coin rotation", "Oct 28", m3["end_value"], m3["trades"], None, m3["max_drawdown_pct"],
                  m3["fees_paid"], None, m3["hold_all"]))
    if m4:
        for sym, d in m4.items():
            tr = d["trade_list"]
            fees = sum(t["balance"] for t in []) if False else None
            other.append(("Model 4", NAMES[sym], "Nov 2", d["end_balance"], d["trades"], 100 * d["right"] / max(1, d["trades"]),
                          dd_from_cash([t["balance"] for t in tr]), d["no_fee_balance"] - d["end_balance"] if d["trades"] else 0.0,
                          d["no_fee_balance"], d["hold_balance"]))
    o_rows = "".join(
        f"<tr><td>{m}</td><td>{c}</td><td>{s}</td><td>{money(b)}</td><td>{chg(b)}</td><td>{n}</td><td>{pct(w)}</td><td>{pct(dd)}</td>"
        f"<td>{'–' if f is None else money(f)}</td><td>{'–' if nf is None else money(nf)}</td><td>{money(h)}</td></tr>"
        for m, c, s, b, n, w, dd, f, nf, h in other)
    m4_note = ("" if m4 else "<p class=note>Model 4 replay still running; rerun <code>python -m review.report</code> after it finishes.</p>")
    m4_tot = ""
    if m4:
        b = sum(d["end_balance"] for d in m4.values())
        nf = sum(d["no_fee_balance"] for d in m4.values())
        h = sum(d["hold_balance"] for d in m4.values())
        n = sum(d["trades"] for d in m4.values())
        r_ = sum(d["right"] for d in m4.values())
        m4_tot = (f"Across its 7 coins model 4 ended at {money(b)} of $700 after {n} trades ({100 * r_ / max(1, n):.0f}% right). "
                  f"Before fees it would be {money(nf)}; holding would be {money(h)}.")

    # ------------------------------------------------ model 5
    yrs = "".join(f"<tr><td>{y['year']}</td><td>{chg(100 + y['total_pct'])}</td><td>{pct(y['max_dd_pct'])}</td>"
                  f"<td>{money(y['fees'])}</td><td>{chg(100 + y['hold_total_pct'])}</td><td>{pct(y['hold_max_dd_pct'])}</td>"
                  f"<td class=small>{y['config']['lookbacks']}, {int(100 * y['config']['vol_target'])}%</td></tr>" for y in wf["years"])
    h26 = ho["holdout_2026"]
    eq5 = pd.Series({pd.Timestamp(k, tz="UTC"): v for k, v in h26["equity"].items()})
    hc = pd.Series({pd.Timestamp(k, tz="UTC"): v for k, v in h26["hold_curve"].items()})
    m5_chart = svg_lines({"Model 5": eq5, "Hold all 7": hc}, colors={"Model 5": "var(--c1)", "Hold all 7": "var(--muted)"})
    lo_only = grid[grid["mode"] == "long_only"].sharpe
    ls = grid[grid["mode"] == "long_short"].sharpe
    s19 = ho["since_oct19"]

    now = datetime.now(timezone.utc)
    html = eval("f'''" + TEMPLATE + "'''", globals(), locals())  # the template is an f-string kept below for readability
    (HERE / "report.html").write_text(html, encoding="utf-8")
    print("wrote", HERE / "report.html")


TEMPLATE = """<!doctype html><html lang=en><head><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1">
<title>Paper Bot Review</title>
<style>
:root{{--bg:#fbfaf7;--fg:#1d1f23;--muted:#6b7079;--line:#e4e2dc;--card:#fff;--up:#0f7b4a;--dn:#c23a3a;
--c0:#3b6fd8;--c1:#0f8f6a;--c2:#d0702c;--c3:#9a52c7;--c4:#c2457a;--c5:#4b8fa8;--c6:#8a8a2e;--c7:#555}}
@media (prefers-color-scheme:dark){{:root:not([data-theme=light]){{--bg:#14161a;--fg:#e8e6e1;--muted:#9aa0a8;--line:#2b2f36;--card:#1b1e23;
--up:#4cc38a;--dn:#ef6b6b;--c0:#7aa2ff;--c1:#4cc8a0;--c2:#f0a060;--c3:#c792ea;--c4:#f07aa8;--c5:#7cc4dc;--c6:#c8c860;--c7:#aaa}}}}
:root[data-theme=dark]{{--bg:#14161a;--fg:#e8e6e1;--muted:#9aa0a8;--line:#2b2f36;--card:#1b1e23;--up:#4cc38a;--dn:#ef6b6b}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--fg);font:16px/1.55 system-ui,-apple-system,"Segoe UI",sans-serif}}
main{{max-width:960px;margin:0 auto;padding:32px 16px 64px}}h1{{font-size:30px;line-height:1.2;margin:0 0 6px}}
h2{{font-size:21px;margin:44px 0 10px;padding-top:12px;border-top:1px solid var(--line)}}h3{{font-size:17px;margin:24px 0 6px}}
p,li{{max-width:70ch}}.sub{{color:var(--muted);margin:0 0 20px}}.up{{color:var(--up)}}.dn{{color:var(--dn)}}
.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px;margin:18px 0}}
.card{{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 16px}}
.card b{{display:block;font-size:24px;line-height:1.2;margin:2px 0}}.card span{{color:var(--muted);font-size:14px}}
.wrap{{overflow-x:auto;margin:10px 0}}table{{border-collapse:collapse;width:100%;font-size:14px;font-variant-numeric:tabular-nums}}
th,td{{padding:7px 9px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}}th{{color:var(--muted);font-weight:600}}
td:first-child,th:first-child,td.l{{text-align:left}}tr.tot td{{font-weight:600}}.small{{font-size:12px;color:var(--muted)}}
.chart{{width:100%;height:auto;background:var(--card);border:1px solid var(--line);border-radius:10px}}
.chart .grid{{stroke:var(--line)}}.chart .base{{stroke:var(--muted);stroke-dasharray:2 3}}.chart .ax{{fill:var(--muted);font-size:11px}}
.chart .lbl{{font-size:11px;font-weight:600}}.note{{color:var(--muted);font-size:14px}}code{{font-size:13px}}
ol li,ul li{{margin:6px 0}}.why b{{display:inline}}
</style></head><body><main>
<h1>Paper bot review</h1>
<p class=sub>All bots on the Hugging Face Space, Oct 19 to Dec 4, 2026, plus the new model 5. Fake money only. Built {now:%Y-%m-%d %H:%M} UTC.</p>

<div class=cards>
<div class=card><span>Model 1, 7 coins, $700 start</span><b class=dn>{money(tot.end_balance)}</b><span>holding the same coins: {money(tot.hold_balance)}</span></div>
<div class=card><span>Model 1 fees paid</span><b class=dn>{money(tot.fees_paid)}</b><span>before fees it was {money(tot.no_fee_balance)}</span></div>
<div class=card><span>Model 2 BTC (best old bot)</span><b class=up>{money(m23['model2_BTCUSDT']['end_balance'])}</b><span>from only {len(m23['model2_BTCUSDT']['trade_list'])} trades</span></div>
<div class=card><span>New model 5, 2026 out-of-sample test</span><b>{money(h26['end'])}</b><span>holding all 7 coins: {money(h26['hold_all'])}</span></div>
</div>

<p><b>In short.</b> The coins fell about 30-35% over these six weeks. Model 1, the 60-minute bot on 7 coins, did worse than
just holding on every coin. Its calls were right a little more often than wrong ({100 * n_right / n_tr:.0f}%) and roughly broke even
before fees, but it traded about {per_day:.0f} times a day per coin and fees ate {money(tot.fees_paid)} of $700. The bots that trade
rarely (model 2, model 3) lost little or made a little. The new model 5 trades a few times a month; in 2026, a year it never saw
while being built, it lost 8.6% while the coins lost 42.5%.</p>

<p class=note><b>Where these numbers come from.</b> The live bots keep their trade history in a private Hugging Face dataset that
this review could not open (no token with access, and the browser was not signed in to Hugging Face). So every number below
is a replay: the same deployed code fed the same Binance spot prices, minute by minute. Checked against the live record that
was known (Oct 16-19): the gold bot replay gave 36 trades, 19 right, $96.59; the real bot had 35 trades, 19 right, $96.74.
BTC: 42 trades, 17 right, $95.25 vs the real 44, 18, $95.48. Separately, the free Space falls asleep after 48 hours with no visitors,
so the real bots were offline for parts of November, and on Dec 4 they all restarted from $100. The replay shows what each bot does
when it runs the whole time, which is the fair test of its rule.</p>

<h2>Model 1: 60-minute snap-back calls, 7 coins</h2>
<p>From Oct 19 16:25 UTC to Dec 4, as if left running. Each bot started with $100. "Worst drop" is the largest fall from a high point.</p>
<div class=wrap><table><tr><th>Coin</th><th>End</th><th>Change</th><th>Trades</th><th>Right</th><th>Worst drop</th><th>Fees paid</th><th>Without fees</th><th>Just holding</th><th>Holding worst drop</th></tr>
{m1_table}</table></div>
{m1_chart}
<p class=note>Daily balance of four of the model 1 bots. The dotted line is $100.</p>
<h3>The official 14-day runs (Oct 19 to Nov 2)</h3>
<div class=wrap><table><tr><th>Coin</th><th>End</th><th>Trades</th><th>Right</th><th>Without fees</th><th>Just holding</th></tr>{w_rows}</table></div>

<h2>Models 2, 3 and 4</h2>
<div class=wrap><table><tr><th>Model</th><th>Coin</th><th>From</th><th>End</th><th>Change</th><th>Trades</th><th>Right</th><th>Worst drop</th><th>Fees</th><th>Without fees</th><th>Just holding</th></tr>
{o_rows}</table></div>
{m4_note}
<ul>
<li><b>Model 2</b> (self-learning, enters only on its strongest scores) mostly sat out. BTC ended up {chg(m23['model2_BTCUSDT']['end_balance'])}
with {len(m23['model2_BTCUSDT']['trade_list'])} trades, but three long trades on bounces made most of that, so it is thin evidence.</li>
<li><b>Model 3</b> (weekly trend rotation) saw no coin trending up and sat in cash, ending at {money(m3['end_value'])} while holding lost about 30%.
That is the trend filter doing its job.</li>
<li><b>Model 4</b> (Kronos forecasts, 4-hour holds). {m4_tot} Kronos samples at random, so a replay is one possible run; another seed would
trade a little differently. On the Space it currently reports "not running yet".</li>
</ul>

<h2>Why they lose</h2>
<ol class=why>
<li><b>Fees, by far the biggest reason.</b> Model 1 trades ~{per_day:.0f} times a day per coin, and each round trip costs 0.12%. Its average trade
made {avg_all:+.3f}% before fees, so it can't cover 0.12%. Over six weeks fees cost {money(tot.fees_paid)}, while before fees the 7 bots
together were at {money(tot.no_fee_balance)} of $700. Research in October already found this (see <code>.claude/memory/research-findings.md</code>);
adding 5 more coins in October multiplied the fees.</li>
<li><b>Losses are bigger than wins.</b> Model 1 bets that a stretched price snaps back. Average winning trade {avg_win:+.2f}%, average losing
trade {avg_loss:+.2f}%. It is right on small wiggles and wrong when a real move keeps going, so being right {100 * n_right / n_tr:.0f}% of the
time earns nothing.</li>
<li><b>Wrong market for the rule.</b> In a falling market, "buy the dip" longs keep losing: since Oct 19 model 1's longs were right
{100 * (longs.gross > 0).mean():.0f}% of the time and its shorts {100 * (shorts.gross > 0).mean():.0f}%.</li>
<li><b>Wrong timeframe.</b> At 60 minutes the typical move is about the size of the fee. Rules that hold for weeks (models 3 and 5) pay
fees a few times a month instead of 14 times a day.</li>
<li><b>Bug: the gold bot runs half-blind.</b> Two of its five inputs (<code>premium_dev_1440</code>, <code>premium_chg_60</code>) come from the
futures premium. On the Space it reads PAXG spot prices, where the premium is always 0, so those two inputs are stuck.</li>
<li><b>Bug: a missing month in the data loader.</b> In the first days of a month Binance hasn't published last month's file yet, and
<code>model2.data</code> filled that whole month with a flat price. Retraining on Dec 1-3 would have learned from a fake flat November.
Fixed: it now reads that month's daily files.</li>
<li><b>Ops: the Space sleeps and forgets.</b> Free Spaces sleep after 48 hours with no visitors, which stops every bot. On Dec 4 they woke up
unable to restore their saved state and all restarted at $100. The new hourly GitHub job now visits the Space every hour.</li>
<li><b>Not the cause:</b> no label leakage was found. Features use only past bars (checked by <code>forecast/test_forecast.py</code>), and the
replay of the live bots matched their real trades. Overfitting is limited: the snap-back calls stayed 51-57% right live, close to the
55% the walk-forward test promised. The edge is real but too small to pay for fees.</li>
</ol>

<h2>The new bot: model 5, slow trend following</h2>
<p>Once a day at the 00:00 UTC close, for each of the 7 coins: count how many of its 30-, 90- and 180-day returns are positive.
Hold a share of that coin's slot (1/7 of the account) to match, smaller for wild coins (sized so each slot swings about 25% a year),
and keep the rest in cash. Only trade when a coin's target moved more than half a slot, so small wiggles cost nothing.
Long-only, no leverage, so it can run on a normal spot account. Costs charged: 0.15% per side (0.1% fee + 0.05% slippage).</p>
<h3>How it was chosen, and the honest test</h3>
<ul>
<li>216 settings were tried on daily prices from 2019 (lookbacks, long-only vs long/short, risk level, trade band).</li>
<li>Walk-forward: for each year 2021-2025, the setting was picked using only the years before it, then scored on that year.</li>
<li>2026 (Jan 1 to Dec 4) was locked away, then scored once with the setting picked on 2019-2025. Nothing was changed after.</li>
<li>Robustness: all 54 long-only settings scored between {lo_only.min():.2f} and {lo_only.max():.2f} on return per unit of risk (2019-2025,
after costs), so the result is not one lucky setting. Long/short was worse (median {ls.median():.2f} vs {lo_only.median():.2f}) and was never picked.</li>
</ul>
<div class=wrap><table><tr><th>Test year</th><th>Model 5</th><th>Worst drop</th><th>Fees per $100</th><th>Hold all 7</th><th>Hold worst drop</th><th>Setting picked</th></tr>{yrs}
<tr class=tot><td>2026 holdout</td><td>{chg(h26['end'])}</td><td>{pct(h26['model5']['max_dd_pct'])}</td><td>{money(h26['fees'])}</td><td>{chg(h26['hold_all'])}</td><td>{pct(h26['hold_all_dd'])}</td><td class=small>(30, 90, 180), 25%</td></tr></table></div>
{m5_chart}
<p class=note>2026, the year model 5 never saw: its balance against holding all 7 coins equally (dotted).</p>
<p><b>What to expect.</b> It is a seatbelt, not a money printer. It lags badly in big bull years (2023: +37% vs +187% for holding) and loses
far less in crashes (2022: -20% vs -57%; 2026: -9% vs -43%). Since Oct 19 it would be at {money(s19['end'])} vs {money(s19['hold_all'])} for holding.
Model 3 did a bit better over those same six weeks ({money(s19['model3_end'])}) because its faster filters left sooner; over the full 2026
holdout model 5 lost less ({money(h26['end'])} vs {money(h26['model3_end'])}) with a smaller worst drop ({pct(h26['model5']['max_dd_pct'])} vs {pct(h26['model3_dd'])}).
Don't trust any backtest of crypto too far: these years had huge swings, and the future can look different.</p>

<h2>Live comparison from here</h2>
<p>Model 5 runs as fake money on GitHub Actions every hour (<code>.github/workflows/paper-bots.yml</code>), starting with the daily
close at 2026-12-06 00:00 UTC. It needs no keys. Each run writes to the <code>paper-bots</code> branch: model 5's account, an audit log
of every decision with the time it was made, and a snapshot of models 1-4 from the Space. The branch README is the side-by-side table.
Over the next weeks, expect model 5 to trade a handful of times, stay mostly in cash while coins keep falling, and pay a few cents
in fees; expect model 1 to keep sliding by roughly 1% a day from fees whatever the market does.</p>
<p class=note>Reproduce: <code>python -m model2.data --symbol SYM</code> for each coin, <code>python -m review.daily</code>, then
<code>python -m review.replay</code>, <code>review.replay_m23</code>, <code>review.replay_m4</code> (Kronos forecasts via
<code>review/kronos_gpu.ipynb</code> on Colab), <code>review.trend</code>, <code>review.report</code>.</p>
</main></body></html>"""


if __name__ == "__main__":
    build()
