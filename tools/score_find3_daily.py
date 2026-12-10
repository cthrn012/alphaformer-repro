#!/usr/bin/env python3
"""Full metric set for daily FinD3 runs (NASDAQ, NYSE, S&P 500, leak-free variants).

    .venv-find3/bin/python tools/score_find3_daily.py "runs/find3_NASDAQ_2026*" "runs/find3_NASDAQ_leakfree_*"

For every finished setting in the given run folders (results/<setting>/pred.npy and
args.txt) it rebuilds the test targets and masks exactly as FinD3's loader does, and
reports, over the test days:

- IC, Rank IC (daily cross-sectional Pearson / Spearman of the predicted return with
  the next-day return), ICIR and Rank ICIR (mean / std of the daily values);
- FinD3's top-5 and top-10 daily buy-and-hold portfolios: cumulative return (FinD3's
  "btl"/IRR), Sharpe (mean / std x 15.87, as FinD3), CAGR and maximum drawdown;
- the equal-weight portfolio of the same stocks on the same days.

Stocks count on a day only if FinD3's mask keeps them (no missing day in the window).
One-epoch smoke tests (train_epochs 1) are skipped. Groups are FinD3's model_id
(NASDAQ, NASDAQ_leakfree, NYSE, SP500, ...); with several groups, Welch t-tests compare
each group with the first. Writes results/find3_daily_scored.csv.
"""
import argparse
import glob
import re
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, ttest_ind

ROOT = Path(__file__).resolve().parent.parent
ANNUAL = 15.87   # FinD3's Sharpe annualization (sqrt(252))


def settings(run):
    for args_file in sorted(Path(run, "results").glob("*/args.txt")):
        setting = args_file.parent
        if (setting / "pred.npy").exists():
            cfg = dict(line.split(" : ", 1) for line in args_file.read_text().splitlines()
                       if " : " in line)
            yield setting, cfg


def load_market(cfg):
    """Close prices (stocks x days, NaN when missing) and test-day indices, as FinD3 loads them."""
    root = Path(cfg["root_path"].replace("../../", str(ROOT) + "/"))
    sup = root / cfg["data_path"] / ".."
    market = cfg["market"]
    tickers = np.genfromtxt(sup / f"{market}_tickers_qualify_dr-0.98_min-5_smooth.csv",
                            dtype=str, delimiter="\t")
    split_file = sup / f"{market}_split.json"
    if split_file.exists():
        split = json.loads(split_file.read_text())
        trade_dates, test_index = split["trade_dates"], split["test_index"]
    else:
        trade_dates, test_index = 1245, 1008
    close = []
    for t in tickers:
        frame = pd.read_csv(root / cfg["data_path"] / f"{market}_{t}_1.csv")
        if market == "NASDAQ":
            frame = frame[:-1]                       # FinD3 drops NASDAQ's last day
        close.append(frame[cfg["target"]].to_numpy()[:trade_dates])
    close = np.array(close, dtype=float)
    missing = np.abs(close + 1234) < 1e-8
    close[missing] = np.nan
    return tickers, close, test_index, trade_dates


def targets(close, test_index, trade_dates, seq_len, n_pred):
    """Per test sample: next-day returns and FinD3's mask (stocks x samples)."""
    seg = np.arange(test_index - seq_len, trade_dates)
    present = ~np.isnan(close[:, seg])
    n = len(seg) - seq_len
    ret, mask = [], []
    for s in range(n)[:n_pred]:
        day = seg[s + seq_len]
        ret.append(close[:, day] / close[:, day - 1] - 1)
        mask.append(present[:, s:s + seq_len + 1].all(axis=1))
    return np.array(ret).T, np.array(mask).T


def portfolio(daily):
    wealth = np.cumprod(1 + daily)
    return dict(cum_return=wealth[-1] - 1, sharpe=daily.mean() / daily.std() * ANNUAL,
                cagr=wealth[-1] ** (252 / len(daily)) - 1,
                mdd=(wealth / np.maximum.accumulate(wealth) - 1).min())


def score(pred, ret, mask):
    ic, ric, top5, top10, market = [], [], [], [], []
    for d in range(pred.shape[1]):
        ok = mask[:, d] & ~np.isnan(ret[:, d])
        p, r = pred[ok, d], ret[ok, d]
        ic.append(np.corrcoef(p, r)[0, 1])
        ric.append(spearmanr(p, r)[0])
        order = np.argsort(-p, kind="stable")
        top5.append(r[order[:5]].mean())
        top10.append(r[order[:10]].mean())
        market.append(r.mean())
    ic, ric = np.array(ic), np.array(ric)
    row = dict(n_days=pred.shape[1], ic=ic.mean(), icir=ic.mean() / ic.std(),
               rank_ic=ric.mean(), rank_icir=ric.mean() / ric.std())
    for name, daily in (("top5", top5), ("top10", top10), ("market", market)):
        row.update({f"{name}_{k}": v for k, v in portfolio(np.array(daily)).items()})
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--out", default=str(ROOT / "results" / "find3_daily_scored.csv"))
    parser.add_argument("--pool-seeds", action="store_true",
                        help="group runs by model id without its _s<seed> suffix (sector runs)")
    args = parser.parse_args()
    runs = sorted(r for pattern in args.runs for r in glob.glob(pattern))
    rows, cache = [], {}
    for run in runs:
        for setting, cfg in settings(run):
            if int(cfg.get("train_epochs", 50)) <= 1 or int(cfg.get("horizon", 0)) > 0:
                continue
            key = (cfg["root_path"], cfg["market"])
            if key not in cache:
                cache[key] = load_market(cfg)
            tickers, close, test_index, trade_dates = cache[key]
            pred = np.load(setting / "pred.npy")[:, :, 0].T          # stocks x samples
            ret, mask = targets(close, test_index, trade_dates, int(cfg["seq_len"]), pred.shape[1])
            group = re.sub(r"_s\d+$", "", cfg["model_id"]) if args.pool_seeds else cfg["model_id"]
            row = dict(group=group, run=Path(run).name, setting=setting.name[-1],
                       **score(pred, ret, mask))
            rows.append(row)
            print(f"{row['group']:16s} {row['run']}/{row['setting']}: Rank IC {row['rank_ic']:+.4f} "
                  f"IC {row['ic']:+.4f} | top-5 return {row['top5_cum_return']:+.3f} "
                  f"Sharpe {row['top5_sharpe']:.2f} MDD {row['top5_mdd']:.3f}", flush=True)
    if not rows:
        raise SystemExit("no finished runs")
    table = pd.DataFrame(rows)
    table.to_csv(args.out, index=False)
    cols = ["ic", "icir", "rank_ic", "rank_icir", "top5_cum_return", "top5_sharpe", "top5_cagr",
            "top5_mdd", "top10_cum_return", "top10_sharpe", "market_cum_return", "market_sharpe"]
    pd.set_option("display.width", 250)
    print("\nmean (std) over runs")
    print(table.groupby("group", sort=False)[cols].agg(["mean", "std"]).round(4).T.to_string())
    groups = list(dict.fromkeys(table.group))
    for other in groups[1:]:
        a, b = table[table.group == groups[0]], table[table.group == other]
        if len(a) > 1 and len(b) > 1:
            p = {c: ttest_ind(a[c], b[c], equal_var=False).pvalue for c in ("rank_ic", "ic", "top5_sharpe")}
            print(f"{groups[0]} vs {other}: Welch p  Rank IC {p['rank_ic']:.3g}  IC {p['ic']:.3g}  "
                  f"top-5 Sharpe {p['top5_sharpe']:.3g}")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
