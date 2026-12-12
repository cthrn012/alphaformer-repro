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

Sector runs (--pool-seeds; groups SEMI, SEMI_zig_mean, ...):
- per sector, every model is compared with FinD3 (the group named like the sector) by a
  paired t-test over test days, on the daily Rank IC, IC and top-5 return averaged over seeds;
- --val also scores the 2024 validation year (pred_val.npy from tools/find3_val_preds.sh)
  and marks, per sector, the ZigHGNN variant with the best validation Rank IC: that is the
  variant to report, chosen without looking at the test year.
"""
import argparse
import glob
import re
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, ttest_ind, ttest_rel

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
        valid_index = split["valid_index"]
    else:
        trade_dates, valid_index, test_index = 1245, 756, 1008
    close = []
    for t in tickers:
        frame = pd.read_csv(root / cfg["data_path"] / f"{market}_{t}_1.csv")
        if market == "NASDAQ":
            frame = frame[:-1]                       # FinD3 drops NASDAQ's last day
        close.append(frame[cfg["target"]].to_numpy()[:trade_dates])
    close = np.array(close, dtype=float)
    missing = np.abs(close + 1234) < 1e-8
    close[missing] = np.nan
    return tickers, close, valid_index, test_index, trade_dates


def targets(close, test_index, trade_dates, seq_len, n_pred):
    """Per sample of the split [test_index, trade_dates): next-day returns and FinD3's mask
    (stocks x samples). For the validation year pass (valid_index, test_index)."""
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
    return row, dict(ic=ic, rank_ic=ric, top5=np.array(top5))


def sector_tests(table, daily, val):
    """Per sector: each model vs FinD3, paired over days (daily values averaged over seeds)."""
    test = table[table.split == "test"]
    sectors = [g for g in dict.fromkeys(test.group) if "_" not in g]
    if not sectors:
        return
    print("\nper sector, test year: mean over seeds; p = paired t-test vs FinD3 over days "
          "(daily values averaged over seeds)" + ("; val = validation Rank IC, * = chosen on validation" if val else ""))
    for sector in sectors:
        groups = [g for g in dict.fromkeys(test.group) if g == sector or g.startswith(sector + "_")]
        mean_daily = {}
        for g in groups:
            keys = [k for k in daily if k[0] == g and k[2] == "test"]
            n = min(len(daily[k]["rank_ic"]) for k in keys)
            mean_daily[g] = {m: np.mean([daily[k][m][:n] for k in keys], axis=0) for m in ("rank_ic", "ic", "top5")}
        chosen = None
        if val:
            v = table[(table.split == "val") & table.group.isin([g for g in groups if g != sector])]
            if len(v):
                chosen = v.groupby("group").rank_ic.mean().idxmax()
        print(f"\n{sector}" + (f"  (chosen on validation: {chosen})" if chosen else ""))
        print(f"  {'model':24s} {'val RIC':>8s} {'Rank IC':>8s} {'p':>6s} {'IC':>8s} {'p':>6s} "
              f"{'top5 Sh':>7s} {'p(ret)':>6s} {'days RIC>':>9s}")
        base = mean_daily[sector]
        for g in groups:
            rows = test[test.group == g]
            vrow = table[(table.split == "val") & (table.group == g)]
            vtxt = f"{vrow.rank_ic.mean():+8.4f}" if len(vrow) else f"{'':8s}"
            cells = []
            for m in ("rank_ic", "ic", "top5"):
                a, b = mean_daily[g][m], base[m]
                n = min(len(a), len(b))
                p = ttest_rel(a[:n], b[:n]).pvalue if g != sector else np.nan
                cells.append("     -" if g == sector else f"{p:6.3f}")
            better = "" if g == sector else f"{np.mean(mean_daily[g]['rank_ic'] > base['rank_ic']):9.2f}"
            name = ("FinD3" if g == sector else g[len(sector) + 1:]) + (" *" if g == chosen else "")
            print(f"  {name:24s} {vtxt} {rows.rank_ic.mean():+8.4f} {cells[0]} {rows.ic.mean():+8.4f} "
                  f"{cells[1]} {rows.top5_sharpe.mean():7.2f} {cells[2]} {better}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--out", default=str(ROOT / "results" / "find3_daily_scored.csv"))
    parser.add_argument("--pool-seeds", action="store_true",
                        help="group runs by model id without its _s<seed> suffix (sector runs)")
    parser.add_argument("--val", action="store_true",
                        help="also score the validation year (needs pred_val.npy from tools/find3_val_preds.sh)")
    args = parser.parse_args()
    runs = sorted(r for pattern in args.runs for r in glob.glob(pattern))
    rows, cache, daily = [], {}, {}
    for run in runs:
        for setting, cfg in settings(run):
            if int(cfg.get("train_epochs", 50)) <= 1 or int(cfg.get("horizon", 0)) > 0:
                continue
            key = (cfg["root_path"], cfg["market"])
            if key not in cache:
                cache[key] = load_market(cfg)
            tickers, close, valid_index, test_index, trade_dates = cache[key]
            group = re.sub(r"_s\d+$", "", cfg["model_id"]) if args.pool_seeds else cfg["model_id"]
            for split, file, (start, stop) in (("val", "pred_val.npy", (valid_index, test_index)),
                                               ("test", "pred.npy", (test_index, trade_dates))):
                if split == "val" and not (args.val and (setting / file).exists()):
                    if args.val:
                        print(f"no {file} in {run} (run tools/find3_val_preds.sh)")
                    continue
                pred = np.load(setting / file)[:, :, 0].T          # stocks x samples
                ret, mask = targets(close, start, stop, int(cfg["seq_len"]), pred.shape[1])
                scored, series = score(pred, ret, mask)
                daily[(group, Path(run).name, split)] = series
                row = dict(group=group, split=split, run=Path(run).name, setting=setting.name[-1], **scored)
                rows.append(row)
            print(f"{row['group']:16s} {row['run']}/{row['setting']}: Rank IC {row['rank_ic']:+.4f} "
                  f"IC {row['ic']:+.4f} | top-5 return {row['top5_cum_return']:+.3f} "
                  f"Sharpe {row['top5_sharpe']:.2f} MDD {row['top5_mdd']:.3f}", flush=True)
    if not rows:
        raise SystemExit("no finished runs")
    table = pd.DataFrame(rows)
    table.to_csv(args.out, index=False)
    full, table = table, table[table.split == "test"]
    cols = ["ic", "icir", "rank_ic", "rank_icir", "top5_cum_return", "top5_sharpe", "top5_cagr",
            "top5_mdd", "top10_cum_return", "top10_sharpe", "market_cum_return", "market_sharpe"]
    pd.set_option("display.width", 250)
    print("\nmean (std) over runs")
    print(table.groupby("group", sort=False)[cols].agg(["mean", "std"]).round(4).T.to_string())
    groups = list(dict.fromkeys(table.group))
    for other in ([] if args.pool_seeds else groups[1:]):   # sectors: per-sector tests below
        a, b = table[table.group == groups[0]], table[table.group == other]
        if len(a) > 1 and len(b) > 1:
            p = {c: ttest_ind(a[c], b[c], equal_var=False).pvalue for c in ("rank_ic", "ic", "top5_sharpe")}
            print(f"{groups[0]} vs {other}: Welch p  Rank IC {p['rank_ic']:.3g}  IC {p['ic']:.3g}  "
                  f"top-5 Sharpe {p['top5_sharpe']:.3g}")
    if args.pool_seeds:
        sector_tests(full, daily, args.val)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
