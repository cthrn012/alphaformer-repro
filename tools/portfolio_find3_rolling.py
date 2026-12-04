#!/usr/bin/env python3
"""Full-ranking portfolios for rolling FinD3 / ZigHGNN runs, after trading costs.

    .venv-find3/bin/python tools/portfolio_find3_rolling.py \\
        FinD3="runs/find3_SP500_test*" ZigHGNN="runs/find3_SP500_topo_test*"

A top-5 portfolio uses 5 of ~480 ranked stocks per day, so a small but steady ranking
edge (Rank IC) is lost in noise. This scores the same saved predictions (pred.npy) with
two portfolios that use the whole ranking, fixed in advance and identical for every model:

  long-short  long the top 10% of stocks by prediction, short the bottom 10%, equal
              weights, rebalanced daily (market-neutral: measures ranking skill only);
  excess      long the top 50 stocks, equal weights, minus the equal-weight portfolio
              of all eligible stocks that day (what a long-only signal adds to the market).

`--hold 5` keeps each day's portfolio for 5 days (5 overlapping sub-portfolios, 1/5 of the
book replaced daily), the standard way to cut turnover without picking a start day.

Costs: `--cost` per side (default 5 bp) times the traded weight, sum |w_t - w_{t-1}|
(portfolio weights are reset daily; drift between rebalances is ignored). Sharpe uses
FinD3's annualisation (x 15.87); for the excess portfolio it is the information ratio.

Stocks, days and next-day returns follow FinD3's loader exactly (score_find3_daily.py).
Each model is NAME=GLOB of run folders; the first model is the reference. Prints, per test
year, net long-short Sharpe and net excess IR (mean over the seeds finished that year),
then results pooled over all years: per seed (seeds with every year) and for the
seed-averaged daily returns, plus a paired comparison with the reference (years better,
and a t-test on the daily difference of seed-averaged net long-short returns).
`--ensemble` first averages, per test year, each seed's daily prediction rank (0..1 among
eligible stocks) and trades that one combined ranking; the seeds column then counts the
seeds in each ensemble. Compare models only when they have the same seeds per year.
Writes results/portfolio_rolling_<market>[_holdN][_ensemble].csv (one row per model, year
and seed).
"""
import argparse
import glob
from pathlib import Path

import numpy as np
import pandas as pd

import score_find3_daily as sc
from random_topk_baseline import run_settings

ROOT = Path(__file__).resolve().parent.parent


def daily_books(pred, ret, mask, frac, top_k, cost, hold=1):
    """Daily gross and net returns and turnover of the long-short and excess portfolios.

    hold > 1: overlapping portfolios (Jegadeesh-Titman). Each day a new sub-portfolio is
    formed from that day's ranking and kept for `hold` days; the book is the average of the
    last `hold` sub-portfolios, so 1/hold of it is replaced per day.
    """
    n_stocks, days = pred.shape
    recent_ls, recent_ex = [], []
    out = {k: np.zeros(days) for k in ("ls", "ls_net", "ex", "ex_net", "ls_turn", "ex_turn")}
    w_ls_prev, w_ex_prev = np.zeros(n_stocks), np.zeros(n_stocks)
    for d in range(days):
        ok = np.where(mask[:, d] & ~np.isnan(ret[:, d]) & ~np.isnan(pred[:, d]))[0]
        order = ok[np.argsort(-pred[ok, d], kind="stable")]
        n = max(1, int(round(frac * len(ok))))
        w_ls = np.zeros(n_stocks)
        w_ls[order[:n]] = 1 / n
        w_ls[order[-n:]] -= 1 / n
        w_ex = np.zeros(n_stocks)
        w_ex[order[:top_k]] = 1 / min(top_k, len(order))
        recent_ls, recent_ex = (recent_ls + [w_ls])[-hold:], (recent_ex + [w_ex])[-hold:]
        w_ls, w_ex = np.mean(recent_ls, axis=0), np.mean(recent_ex, axis=0)
        r = np.nan_to_num(ret[:, d])
        market = r[ok].mean()
        turn_ls, turn_ex = np.abs(w_ls - w_ls_prev).sum(), np.abs(w_ex - w_ex_prev).sum()
        out["ls"][d] = w_ls @ r
        out["ls_net"][d] = out["ls"][d] - cost * turn_ls
        out["ex"][d] = w_ex @ r - market
        out["ex_net"][d] = out["ex"][d] - cost * turn_ex
        out["ls_turn"][d], out["ex_turn"][d] = turn_ls, turn_ex
        w_ls_prev, w_ex_prev = w_ls, w_ex
    return out


def sharpe(x):
    return x.mean() / x.std() * sc.ANNUAL if x.std() > 0 else np.nan


def model_years(name, pattern, folders, args):
    """{year: {seed: books}} for one model."""
    result = {}
    for folder in folders:
        year = Path(folder).name.split("_test")[-1]
        cfg = dict(root_path=str(Path(folder).resolve()), data_path="stock_sup/2013-01-01",
                   market=args.market, target="Close")
        _, close, test_index, trade_dates = sc.load_market(cfg)
        runs = []
        for run, setting, run_cfg in run_settings([pattern], folder, args.market):
            pred = np.load(setting / "pred.npy")[:, :, 0].T
            ret, mask = sc.targets(close, test_index, trade_dates, int(run_cfg["seq_len"]), pred.shape[1])
            seed = run_cfg.get("seed", Path(run).name)
            if args.seeds and str(seed) not in args.seeds:
                continue
            runs.append((seed, pred, ret, mask))
        if args.ensemble and runs:
            days = min(r[1].shape[1] for r in runs)
            _, _, ret, mask = min(runs, key=lambda r: r[1].shape[1])
            pred = np.nanmean([rank_scores(r[1][:, :days], ret, mask) for r in runs], axis=0)
            runs = [(f"ens{len(runs)}", pred, ret, mask)]
        for seed, pred, ret, mask in runs:
            result.setdefault(year, {})[seed] = daily_books(pred, ret, mask, args.frac, args.top_k, args.cost, args.hold)
    return result


def rank_scores(pred, ret, mask):
    """Each day: rank of a stock's prediction among the eligible stocks, scaled to 0..1."""
    out = np.full(pred.shape, np.nan)
    for d in range(pred.shape[1]):
        ok = mask[:, d] & ~np.isnan(ret[:, d]) & ~np.isnan(pred[:, d])
        out[ok, d] = pd.Series(pred[ok, d]).rank().to_numpy() / max(1, ok.sum())
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("models", nargs="+", metavar="NAME=GLOB")
    parser.add_argument("--market", default="SP500")
    parser.add_argument("--windows", default="data/find3/SP500_test*")
    parser.add_argument("--frac", type=float, default=0.1, help="long-short: top / bottom share")
    parser.add_argument("--top-k", type=int, default=50, help="excess portfolio size")
    parser.add_argument("--cost", type=float, default=0.0005, help="cost per side (0.0005 = 5 bp)")
    parser.add_argument("--hold", type=int, default=1, help="holding period in days (overlapping portfolios)")
    parser.add_argument("--seeds", nargs="*", default=None, help="only these seeds (e.g. --seeds 0)")
    parser.add_argument("--ensemble", action="store_true",
                        help="average the seeds' daily prediction ranks per test year before trading")
    args = parser.parse_args()
    folders = sorted(glob.glob(str(ROOT / args.windows)) or glob.glob(args.windows))
    years = [Path(f).name.split("_test")[-1] for f in folders]
    models = dict(m.split("=", 1) for m in args.models)

    data, rows = {}, []
    for name, pattern in models.items():
        data[name] = model_years(name, str(ROOT / pattern) if not Path(pattern).is_absolute() else pattern,
                                 folders, args)
        for year, seeds in data[name].items():
            for seed, b in seeds.items():
                rows.append(dict(model=name, year=year, seed=seed, days=len(b["ls"]),
                                 n_seeds=int(seed[3:]) if str(seed).startswith("ens") else 1,
                                 ls_sharpe=sharpe(b["ls"]), ls_sharpe_net=sharpe(b["ls_net"]),
                                 ls_return_net=b["ls_net"].sum(), ls_turnover=b["ls_turn"][1:].mean(),
                                 ex_ir=sharpe(b["ex"]), ex_ir_net=sharpe(b["ex_net"]),
                                 ex_return_net=b["ex_net"].sum(), ex_turnover=b["ex_turn"][1:].mean()))
    table = pd.DataFrame(rows)
    tag = ("" if args.hold == 1 else f"_hold{args.hold}") + ("_ensemble" if args.ensemble else "")
    out = ROOT / "results" / f"portfolio_rolling_{args.market}{tag}.csv"
    table.to_csv(out, index=False)

    print(f"Net of {args.cost * 1e4:g} bp per side. LS = long top {args.frac:.0%} / short bottom "
          f"{args.frac:.0%}; EX = top {args.top_k} minus equal-weight market. Holding period {args.hold} "
          f"day(s). {'Seed ensemble (mean prediction rank)' if args.ensemble else 'Mean over seeds'}.")
    per_year = table.groupby(["year", "model"])[["ls_sharpe_net", "ex_ir_net"]].mean().unstack("model")
    seeds = table.groupby(["year", "model"]).n_seeds.sum().unstack("model")
    compact = pd.DataFrame({"year": per_year.index})
    for name in models:
        compact[f"{name[:6]}_LS"] = per_year[("ls_sharpe_net", name)].values if name in table.model.values else np.nan
        compact[f"{name[:6]}_EX"] = per_year[("ex_ir_net", name)].values if name in table.model.values else np.nan
    compact["seeds"] = ["/".join(str(int(seeds.loc[y, m])) if m in seeds and not np.isnan(seeds.loc[y, m]) else "0"
                                 for m in models) for y in per_year.index]
    print(compact.round(2).to_string(index=False))

    print("\nPooled over all years (net):")
    pooled = {}
    for name in models:
        have = [y for y in years if y in data[name]]
        complete = [s for s in set.intersection(*(set(data[name][y]) for y in have))] if have else []
        line = f"{name}: years {len(have)}/{len(years)}"
        if complete and len(have) == len(years):
            ls = [sharpe(np.concatenate([data[name][y][s]["ls_net"] for y in years])) for s in complete]
            ex = [sharpe(np.concatenate([data[name][y][s]["ex_net"] for y in years])) for s in complete]
            line += (f"; {len(complete)} seeds with every year: LS Sharpe {np.mean(ls):.2f} (+/- {np.std(ls):.2f}), "
                     f"EX IR {np.mean(ex):.2f} (+/- {np.std(ex):.2f})")
        avg = {y: {k: np.mean([b[k] for b in data[name][y].values()], axis=0)
                   for k in ("ls", "ls_net", "ex", "ex_net")} for y in have}
        if have:
            ls_all = np.concatenate([avg[y]["ls_net"] for y in have])
            ex_all = np.concatenate([avg[y]["ex_net"] for y in have])
            t_ls = ls_all.mean() / ls_all.std() * np.sqrt(len(ls_all))
            line += (f"; seed-averaged: LS Sharpe {sharpe(ls_all):.2f} (t {t_ls:+.1f}; before costs "
                     f"{sharpe(np.concatenate([avg[y]['ls'] for y in have])):.2f}), "
                     f"EX IR {sharpe(ex_all):.2f} (before costs "
                     f"{sharpe(np.concatenate([avg[y]['ex'] for y in have])):.2f}), "
                     f"LS turnover {table[table.model == name].ls_turnover.mean():.2f}/day")
        pooled[name] = avg
        print(line)

    ref = list(models)[0]
    for name in list(models)[1:]:
        both = [y for y in years if y in pooled[ref] and y in pooled[name]]
        if not both:
            continue
        better_ls = sum(sharpe(pooled[name][y]["ls_net"]) > sharpe(pooled[ref][y]["ls_net"]) for y in both)
        better_ex = sum(sharpe(pooled[name][y]["ex_net"]) > sharpe(pooled[ref][y]["ex_net"]) for y in both)
        diff = np.concatenate([pooled[name][y]["ls_net"][:min(len(pooled[name][y]["ls_net"]),
                                                             len(pooled[ref][y]["ls_net"]))]
                               - pooled[ref][y]["ls_net"][:min(len(pooled[name][y]["ls_net"]),
                                                              len(pooled[ref][y]["ls_net"]))] for y in both])
        t = diff.mean() / diff.std() * np.sqrt(len(diff))
        print(f"{name} vs {ref}: better LS in {better_ls}/{len(both)} years, better EX in {better_ex}/{len(both)}; "
              f"daily LS difference {252 * diff.mean():+.3f}/yr (t {t:+.1f})")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
