#!/usr/bin/env python3
"""Random stock picking as a baseline for FinD3's top-k portfolio metric.

    .venv-find3/bin/python tools/random_topk_baseline.py --market NASDAQ --compare ours=2.03 paper=2.32
    .venv-find3/bin/python tools/random_topk_baseline.py --market NYSE --runs "runs/find3_NYSE_*"

Each test day it buys k stocks drawn at random from the stocks FinD3 would score that
day (same test days, same mask: no missing day in the 120-day window), equal weight,
held one day, and computes the cumulative return and FinD3's Sharpe (mean / std x 15.87).
Repeating this --sims times gives the distribution a model's top-k Sharpe has to beat.
Prints its percentiles and, for each --compare value or each finished FinD3 run (--runs,
scored with tools/score_find3_daily.py), the share of random draws it beats; 95% or more
is roughly p < 0.05 against picking at random.

Markets: NASDAQ and NYSE from data/find3/NASDAQ_NYSE (tools/find3_prep.py), SP500 from
data/find3/SP500 (tools/find3_prep_sp500.py); --root overrides the folder.

Several test years (rolling windows from tools/find3_rolling_prep.sh, runs from
tools/find3_rolling.sh):

    .venv-find3/bin/python tools/random_topk_baseline.py --market SP500 \
        --windows "data/find3/SP500_test*" --runs "runs/find3_SP500_test*"

prints, per test year, the random distribution, the equal-weight market, FinD3's Sharpe
(mean over seeds) and the share of random draws it beats, its Rank IC and t; then the
same over all years pooled (daily returns of every year joined end to end; random draws
joined draw by draw), which is far more telling than any single year. Writes
results/find3_rolling_<market>.csv.
"""
import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd

import score_find3_daily as sc

ROOT = Path(__file__).resolve().parent.parent


def random_portfolios(ret, mask, k, sims, seed):
    """Sharpe and cumulative return of `sims` random daily top-k portfolios."""
    rng = np.random.default_rng(seed)
    daily = np.empty((sims, ret.shape[1]))
    for d in range(ret.shape[1]):
        ok = np.where(mask[:, d] & ~np.isnan(ret[:, d]))[0]
        pick = np.argpartition(rng.random((sims, len(ok))), k, axis=1)[:, :k]
        daily[:, d] = ret[ok, d][pick].mean(axis=1)
    sharpe = daily.mean(axis=1) / daily.std(axis=1) * sc.ANNUAL
    return sharpe, np.prod(1 + daily, axis=1) - 1


def run_settings(patterns, folder, market):
    """Finished FinD3 settings whose data folder is `folder`."""
    folder = Path(folder).resolve()
    for run in sorted(r for pattern in patterns for r in glob.glob(pattern)):
        for setting, cfg in sc.settings(run):
            if (int(cfg.get("train_epochs", 50)) > 1 and cfg["market"] == market
                    and Path(cfg["root_path"].replace("../../", str(ROOT) + "/")).resolve() == folder):
                yield run, setting, cfg


def model_daily(pred, ret, mask, k):
    """Daily top-k return and Rank IC of one run."""
    top, ric = [], []
    for d in range(pred.shape[1]):
        ok = mask[:, d] & ~np.isnan(ret[:, d])
        p, r = pred[ok, d], ret[ok, d]
        top.append(r[np.argsort(-p, kind="stable")[:k]].mean())
        ric.append(pd.Series(p).rank().corr(pd.Series(r).rank()))
    return np.array(top), np.array(ric)


def sharpe_of(daily):
    return daily.mean(axis=-1) / daily.std(axis=-1) * sc.ANNUAL


def random_daily(ret, mask, k, sims, seed):
    rng = np.random.default_rng(seed)
    daily = np.empty((sims, ret.shape[1]))
    for d in range(ret.shape[1]):
        ok = np.where(mask[:, d] & ~np.isnan(ret[:, d]))[0]
        pick = np.argpartition(rng.random((sims, len(ok))), k, axis=1)[:, :k]
        daily[:, d] = ret[ok, d][pick].mean(axis=1)
    return daily


def rolling(args):
    rows, pooled_rand, pooled_model, pooled_market, pooled_ric = [], [], {}, [], []
    for folder in sorted(glob.glob(args.windows)):
        year = Path(folder).name.split("_test")[-1]
        cfg = dict(root_path=str(Path(folder).resolve()), data_path="stock_sup/2013-01-01",
                   market=args.market, target="Close")
        _, close, test_index, trade_dates = sc.load_market(cfg)
        runs = list(run_settings(args.runs, folder, args.market))
        n_days = None
        model = {}
        for run, setting, run_cfg in runs:
            pred = np.load(setting / "pred.npy")[:, :, 0].T
            ret, mask = sc.targets(close, test_index, trade_dates, int(run_cfg["seq_len"]), pred.shape[1])
            model[run_cfg.get("seed", Path(run).name)] = model_daily(pred, ret, mask, args.k)
            n_days = pred.shape[1] if n_days is None else min(n_days, pred.shape[1])
        ret, mask = sc.targets(close, test_index, trade_dates, args.seq_len, n_days or 10 ** 9)
        days = ret.shape[1]
        rand = random_daily(ret, mask, args.k, args.sims, args.seed + int(year))
        market = np.array([ret[mask[:, d] & ~np.isnan(ret[:, d]), d].mean() for d in range(days)])
        rand_sharpe = sharpe_of(rand)
        row = dict(year=year, days=days, stocks=int(mask.any(axis=1).sum()), runs=len(model),
                   random_median=np.median(rand_sharpe), random_95=np.percentile(rand_sharpe, 95),
                   market_sharpe=sharpe_of(market))
        pooled_rand.append(rand)
        pooled_market.append(market)
        if model:
            sharpes = [sharpe_of(top[:days]) for top, _ in model.values()]
            ric = np.nanmean([r[:days] for _, r in model.values()], axis=0)
            row.update(find3_sharpe=np.mean(sharpes), find3_sharpe_std=np.std(sharpes),
                       beats_random=(rand_sharpe < np.mean(sharpes)).mean(),
                       rank_ic=np.nanmean(ric), rank_ic_t=np.nanmean(ric) / np.nanstd(ric) * np.sqrt(days))
            pooled_ric.append(ric)
            for seed, (top, _) in model.items():
                pooled_model.setdefault(seed, {})[year] = top[:days]
        rows.append(row)
    table = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    print(table.round(3).to_string(index=False))
    rand = np.concatenate(pooled_rand, axis=1)
    rand_sharpe = sharpe_of(rand)
    years_with_runs = [r["year"] for r in rows if r["runs"]]
    print(f"\npooled over {len(rows)} test years ({rand.shape[1]} days): random top-{args.k} Sharpe median "
          f"{np.median(rand_sharpe):.2f}, 95% {np.percentile(rand_sharpe, 95):.2f}; "
          f"equal-weight market {sharpe_of(np.concatenate(pooled_market)):.2f}")
    complete = {seed: np.concatenate([per[y] for y in years_with_runs])
                for seed, per in pooled_model.items() if set(per) == set(years_with_runs)}
    if complete and len(years_with_runs) == len(rows):
        sharpes = [sharpe_of(d) for d in complete.values()]
        ric = np.concatenate(pooled_ric)
        print(f"FinD3 ({len(complete)} seeds with every year): Sharpe {np.mean(sharpes):.2f} "
              f"(std {np.std(sharpes):.2f}), beats {100 * (rand_sharpe < np.mean(sharpes)).mean():.1f}% of random; "
              f"Rank IC {np.nanmean(ric):+.4f} (t {np.nanmean(ric) / np.nanstd(ric) * np.sqrt(ric.size):+.1f}); "
              f"years above random's 95%: {(table.find3_sharpe > table.random_95).sum()} of {len(rows)}")
    elif years_with_runs:
        print(f"FinD3 runs found for {len(years_with_runs)} of {len(rows)} years; pooled FinD3 line once all are done")
    out = ROOT / "results" / f"find3_rolling_{args.market}.csv"
    table.to_csv(out, index=False)
    print(f"wrote {out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--market", choices=["NASDAQ", "NYSE", "SP500"], default="NASDAQ")
    parser.add_argument("--root", default=None, help="FinD3 data folder (default by market)")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--seq-len", type=int, default=120)
    parser.add_argument("--sims", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--compare", nargs="*", default=[], metavar="LABEL=SHARPE")
    parser.add_argument("--runs", nargs="*", default=[], help="FinD3 run folders (globs)")
    parser.add_argument("--windows", default=None, help="data folders, one per test year (glob)")
    args = parser.parse_args()
    if args.windows:
        return rolling(args)
    folder = args.root or str(ROOT / "data" / "find3" / ("SP500" if args.market == "SP500" else "NASDAQ_NYSE"))
    cfg = dict(root_path=str(Path(folder).resolve()), data_path="stock_sup/2013-01-01",
               market=args.market, target="Close")
    _, close, test_index, trade_dates = sc.load_market(cfg)
    ret, mask = sc.targets(close, test_index, trade_dates, args.seq_len, 10 ** 9)
    sharpe, cum = random_portfolios(ret, mask, args.k, args.sims, args.seed)
    pct = lambda x: np.percentile(x, [5, 50, 95, 99])
    print(f"{args.market}: {ret.shape[1]} test days, {mask.any(axis=1).sum()} stocks, random top-{args.k}, "
          f"{args.sims} draws")
    print("  Sharpe            5% {:.2f}  median {:.2f}  95% {:.2f}  99% {:.2f}".format(*pct(sharpe)))
    print("  cumulative return 5% {:+.2f}  median {:+.2f}  95% {:+.2f}  99% {:+.2f}".format(*pct(cum)))
    compare = [(label, float(value)) for label, value in (c.split("=", 1) for c in args.compare)]
    if args.runs and args.k not in (5, 10):
        raise SystemExit("--runs compares FinD3's top-5 or top-10 portfolio; use --k 5 or 10")
    for run, setting, run_cfg in run_settings(args.runs, folder, args.market):
        pred = np.load(setting / "pred.npy")[:, :, 0].T
        r, m = sc.targets(close, test_index, trade_dates, int(run_cfg["seq_len"]), pred.shape[1])
        row = sc.score(pred, r, m)     # FinD3 drops the last partial test batch (a few days)
        compare.append((f"{Path(run).name}/{setting.name[-1]}", row[f"top{args.k}_sharpe"]))
    for label, value in compare:
        print(f"  {label}: Sharpe {value:.2f} beats {100 * (sharpe < value).mean():.1f}% of random picks")


if __name__ == "__main__":
    main()
