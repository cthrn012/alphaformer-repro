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
"""
import argparse
import glob
from pathlib import Path

import numpy as np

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
    args = parser.parse_args()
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
    for run in sorted(r for pattern in args.runs for r in glob.glob(pattern)):
        for setting, run_cfg in sc.settings(run):
            if int(run_cfg.get("train_epochs", 50)) <= 1 or run_cfg["market"] != args.market:
                continue
            pred = np.load(setting / "pred.npy")[:, :, 0].T
            r, m = sc.targets(close, test_index, trade_dates, int(run_cfg["seq_len"]), pred.shape[1])
            row = sc.score(pred, r, m)     # FinD3 drops the last partial test batch (a few days)
            compare.append((f"{Path(run).name}/{setting.name[-1]}", row[f"top{args.k}_sharpe"]))
    for label, value in compare:
        print(f"  {label}: Sharpe {value:.2f} beats {100 * (sharpe < value).mean():.1f}% of random picks")


if __name__ == "__main__":
    main()
