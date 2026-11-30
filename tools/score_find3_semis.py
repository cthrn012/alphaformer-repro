#!/usr/bin/env python3
"""Score FinD3 runs on the 5-minute semis data like the semis baselines.

    .venv-find3/bin/python tools/score_find3_semis.py runs/find3_SEMIS5M_h1_*

For each run folder (tools/find3_run.sh SEMIS5M) it reads the test predictions
FinD3 saved (results/<setting>/pred.npy) and the run's settings (args.txt), puts
each prediction at the bar it was made (the last input bar), and scores it with
the rules of tools/score_semis.py and semis-research/baseline_reversal.py:

- IC and Rank IC against the return over the next `horizon` bars, only targets
  that end before the close; t uses every `horizon`-th bar (overlapping targets).
- Long the top 3 / short the bottom 3 of the 10 stocks, trading every `horizon`
  bars within each day and flat overnight. Sharpe before and after costs (bp per
  unit turnover), CAGR and maximum drawdown of the net book.
- The 1-bar reversal baseline (minus the last bar's return) on the same test bars.

Prints one row per run and mean (std) over runs; writes results/find3_semis5m_h<h>.csv.
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MIN_STOCKS, N_SIDE = 8, 3       # as semis-research/baseline_reversal.py


def rank_ic(signal, fwd, method="spearman"):
    s, f = signal.where(fwd.notna()), fwd.where(signal.notna())
    valid = s.notna().sum(axis=1) >= MIN_STOCKS
    if method == "spearman":
        s, f = s.rank(axis=1), f.rank(axis=1)
    s, f = s.sub(s.mean(axis=1), axis=0), f.sub(f.mean(axis=1), axis=0)
    ic = (s * f).sum(axis=1) / np.sqrt((s ** 2).sum(axis=1) * (f ** 2).sum(axis=1))
    return ic.where(valid)


def long_short(signal, fwd, cost_bps):
    s = signal.where(fwd.notna())
    n = s.notna().sum(axis=1)
    r = s.rank(axis=1)
    w = r.gt(n - N_SIDE, axis=0).astype(float) / N_SIDE - r.le(N_SIDE).astype(float) / N_SIDE
    w = w.where(n >= MIN_STOCKS, 0.0, axis=0).fillna(0.0)
    gross = (w * fwd.fillna(0.0)).sum(axis=1)
    turnover = w.diff().abs().sum(axis=1).fillna(w.abs().sum(axis=1))
    return gross, gross - turnover * cost_bps / 1e4, turnover


def sharpe(x, ppy):
    return np.nan if len(x) < 2 or x.std() == 0 else x.mean() / x.std() * np.sqrt(ppy)


def forward(px, h):
    fwd = px.shift(-h) / px - 1
    day = pd.Series(px.index.date, index=px.index)
    return fwd.where(day.eq(day.shift(-h)), axis=0)


def score(signal, px, test_start, h, costs):
    fwd = forward(px, h)
    signal = signal.reindex(index=px.index, columns=px.columns)
    test = px.index >= pd.Timestamp(test_start)
    ic = rank_ic(signal, fwd, "pearson")[test].dropna()
    ric = rank_ic(signal, fwd)[test].dropna()
    sample = ric.iloc[::h]
    slot = pd.Series(range(len(px)), index=px.index).groupby(px.index.date).cumcount()
    trade = test & (slot.values % h == 0)
    n_days = len(set(px.index[test].date))
    row = dict(n_bars=int(ric.size), ic=ic.mean(), rank_ic=ric.mean(),
               t=sample.mean() / sample.std() * np.sqrt(sample.size))
    for cost in costs:
        gross, net, turnover = long_short(signal[trade], fwd[trade], cost)
        ppy = len(gross) / (n_days / 252)
        row[f"sharpe_{cost:g}bp"] = sharpe(net, ppy)
        wealth = (1 + net).cumprod()
        row[f"cagr_{cost:g}bp"] = wealth.iloc[-1] ** (252 / n_days) - 1
        row[f"mdd_{cost:g}bp"] = (wealth / wealth.cummax() - 1).min()
        row["turnover"] = turnover.mean()
        row["breakeven_bp"] = 1e4 * gross.mean() / turnover.mean()
    return row


def load_run(run):
    setting = next(Path(run, "results").glob("*/args.txt")).parent
    args = dict(line.split(" : ", 1) for line in setting.joinpath("args.txt").read_text().splitlines()
                if " : " in line)
    pred = np.load(setting / "pred.npy")[:, :, 0]           # samples x stocks
    return args, pred


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--costs", default="0,0.5,1,2")
    args = parser.parse_args()
    costs = [float(c) for c in args.costs.split(",")]
    runs = sorted(r for pattern in args.runs for r in glob.glob(pattern))
    rows, cache, h_seen = [], {}, set()
    for run in runs:
        try:
            cfg, pred = load_run(run)
        except (StopIteration, FileNotFoundError):
            print(f"skipped {run}: no predictions yet")
            continue
        h, seq_len = int(cfg["horizon"]), int(cfg["seq_len"])
        h_seen.add(h)
        sup = Path(cfg["root_path"].replace("../../", str(ROOT) + "/")) / "stock_sup"
        if sup not in cache:
            tickers = (sup / f"{cfg['market']}_tickers_qualify_dr-0.98_min-5_smooth.csv").read_text().split()
            px = pd.DataFrame({t: pd.read_csv(sup / "2013-01-01" / f"{cfg['market']}_{t}_1.csv",
                                              index_col="date", parse_dates=["date"])["Close"]
                               for t in tickers}).replace(-1234.0, np.nan)
            cache[sup] = (px, json.loads((sup / f"{cfg['market']}_split.json").read_text()))
        px, split = cache[sup]
        # test segment starts seq_len bars before the test; a sample's base bar is its last input bar
        seg = np.arange(split["test_index"] - seq_len, split["trade_dates"])
        day = px.index.date
        starts = [s for s in range(len(seg) - seq_len)
                  if s + seq_len - 1 + h < len(seg)
                  and day[seg[s + seq_len - 1]] == day[seg[s + seq_len - 1 + h]]]
        base = seg[np.array(starts[:len(pred)]) + seq_len - 1]
        signal = pd.DataFrame(pred, index=px.index[base], columns=px.columns)
        test_start = str(px.index[split["test_index"]].date())
        row = dict(model="find3", run=Path(run).name, horizon=h, seed=cfg.get("seed"),
                   **score(signal, px, test_start, h, costs))
        rows.append(row)
        if ("reversal", h) not in cache:
            rev = -(px / px.shift(1) - 1)
            cache[("reversal", h)] = dict(model="reversal_1bar", run="-", horizon=h, seed="-",
                                          **score(rev, px, test_start, h, costs))
    if not rows:
        raise SystemExit("no finished runs")
    rows += [v for k, v in cache.items() if isinstance(k, tuple)]
    table = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(table.round(4).to_string(index=False))
    num = table.select_dtypes("number").columns.drop(["horizon", "n_bars"])
    print("\nmean (std) over runs")
    print(table.groupby(["model", "horizon"])[list(num)].agg(["mean", "std"]).round(4).T.to_string())
    for h in sorted(h_seen):
        out = ROOT / "results" / f"find3_semis5m_h{h}.csv"
        table[table.horizon == h].to_csv(out, index=False)
        print(f"wrote {out}")


if __name__ == "__main__":
    main()
