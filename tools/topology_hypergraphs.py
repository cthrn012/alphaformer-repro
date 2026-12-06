#!/usr/bin/env python3
"""Daily zigzag-topology hypergraphs for FinD3 (offline; history only).

    python tools/topology_hypergraphs.py                     # S&P 500, every trading day
    python tools/topology_hypergraphs.py --market NASDAQ     # FinD3's NASDAQ / NYSE data (RSR)
    (needs dionysus, pandas, pyarrow; data/sp500_returns.parquet from zigzag_prototype.py)

For every trading day t with enough history it runs tools/zigzag_prototype.py's pipeline
on returns up to and including t: 15 patch graphs over the past 120 days (mutual top-5
correlations over 40 days), zigzag persistence of their clique complexes, and
  - hyperedges: groups of 3+ stocks linked in 5+ consecutive patches (tickers),
  - a 200-number topology vector: H0 and H1 zigzag persistence images (10 x 10 each).
FinD3 predicting day t+1 uses the entry of day t, its last input day.

--market NASDAQ or NYSE reads daily returns from FinD3's input folder
(data/find3/NASDAQ_NYSE, tools/find3_prep.py): close-to-close returns do not depend on
RSR's price scaling, so the topology cannot use its look-ahead. Writes
data/topology/<market>_zigzag.pkl.

--linger 5: steadier hypergraphs from an existing file (--base, default
data/topology/<market>_zigzag.pkl). Day t uses every group that was a hyperedge on any of
days t-4..t, so a group does not vanish the first day one patch misses it; groups are
kept as they were (no merging). Topology images are copied unchanged. On the S&P 500 this
cuts the daily churn of hyperedges from 0.96 to 0.25. Writes <market>_zigzag_linger5.pkl.

--min-patches M --grace R: hyperedges from edges with a run of >= M consecutive patches
that ended at most R patches before the latest (tools/tradeoff_sweep.py: R = 14, the
default rule, keeps old groups until they leave the window and adapts ~45 days slower
after a regime change). Topology images are copied from --base; writes
<market>_zigzag_m<M>g<R>.pkl. Only the patch graphs are recomputed (no zigzag).

Writes data/topology/sp500_zigzag.pkl: {"days": [YYYY-MM-DD], "groups": [[[tickers]]],
"images": float32 array (days x 200), "settings": {...}}.
"""
import argparse
import pickle
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

import zigzag_prototype as zp

ROOT = Path(__file__).resolve().parent.parent
SET = dict(window=120, patches=15, corr_window=40, k=5, mutual=True, min_patches=5)


def one_day(args):
    values, tickers, day = args
    step = SET["window"] // SET["patches"]
    ends = [SET["corr_window"] - 1 + step * (p + 1) for p in range(SET["patches"])]
    graphs = [zp.knn_edges(values[e - SET["corr_window"] + 1:e + 1], SET["k"], SET["mutual"]) for e in ends]
    (h0, h1), _, last = zp.zigzag(graphs, len(tickers))
    groups = [[tickers[i] for i in g] for g in zp.hyperedges(graphs, SET["min_patches"])]
    image = np.concatenate([zp.persistence_image(h0, last).ravel(), zp.persistence_image(h1, last).ravel()])
    return day, groups, image.astype(np.float32)


def recent_day(args):
    values, tickers, day, m, grace = args
    step = SET["window"] // SET["patches"]
    ends = [SET["corr_window"] - 1 + step * (p + 1) for p in range(SET["patches"])]
    graphs = [zp.knn_edges(values[e - SET["corr_window"] + 1:e + 1], SET["k"], SET["mutual"]) for e in ends]
    return day, [[tickers[i] for i in g] for g in zp.components(zp.recent_edges(graphs, m, grace))]


def recent(args, ret):
    with open(args.base, "rb") as f:
        base = pickle.load(f)
    jobs = ((v, t, d, args.min_patches, args.grace) for v, t, d in tasks(ret))
    with Pool(args.processes) as pool:
        found = dict(pool.imap(recent_day, jobs, chunksize=16))
    groups = [found[d] for d in base["days"]]
    with open(args.out, "wb") as f:
        pickle.dump(dict(base, groups=groups, settings=dict(base["settings"], min_patches=args.min_patches,
                                                             grace=args.grace)), f)
    sizes = [len(g) for gs in groups for g in gs]
    print(f"wrote {args.out}: {len(groups)} days, {len(sizes) / len(groups):.1f} hyperedges/day, "
          f"mean size {np.mean(sizes):.1f}")


def linger(args):
    """Hypergraph of day t: every group that was a hyperedge on any of days t-D+1..t."""
    with open(args.base, "rb") as f:
        base = pickle.load(f)
    groups = []
    for t in range(len(base["days"])):
        seen = {}
        for s in range(max(0, t - args.linger + 1), t + 1):
            for g in base["groups"][s]:
                seen[frozenset(g)] = sorted(g)
        groups.append(list(seen.values()))
    settings = dict(base["settings"], linger=args.linger, base=str(args.base))
    with open(args.out, "wb") as f:
        pickle.dump(dict(days=base["days"], groups=groups, images=base["images"], settings=settings), f)

    def churn(gs):   # share of a day's hyperedges that are new or gone vs the day before
        return np.mean([len({frozenset(g) for g in gs[t]} ^ {frozenset(g) for g in gs[t - 1]})
                        / max(1, len(gs[t])) for t in range(1, len(gs))])
    sizes = [len(g) for gs in groups for g in gs]
    print(f"wrote {args.out}: {len(groups)} days, {np.mean([len(g) for g in groups]):.1f} hyperedges/day "
          f"(base {np.mean([len(g) for g in base['groups']]):.1f}), mean size {np.mean(sizes):.1f}; "
          f"daily churn {churn(groups):.2f} (base {churn(base['groups']):.2f})")


def tasks(ret):
    need = SET["window"] + SET["corr_window"]
    for t in range(need - 1, len(ret)):
        hist = ret.iloc[t - need + 1:t + 1]
        hist = hist.loc[:, hist.notna().all()]
        yield hist.to_numpy(), list(hist.columns), str(ret.index[t].date())


def rsr_returns(market):
    """Daily returns (date x ticker) from FinD3's NASDAQ/NYSE CSVs; -1234 = missing."""
    sup = ROOT / "data" / "find3" / "NASDAQ_NYSE" / "stock_sup"
    tickers = np.genfromtxt(sup / f"{market}_tickers_qualify_dr-0.98_min-5_smooth.csv", dtype=str)
    close = {}
    for t in tickers:
        frame = pd.read_csv(sup / "2013-01-01" / f"{market}_{t}_1.csv", index_col="date", parse_dates=["date"])
        close[t] = frame["Close"].where(frame["Close"] > -1000)
    return pd.DataFrame(close).pct_change(fill_method=None).iloc[1:]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--market", choices=["SP500", "NASDAQ", "NYSE"], default="SP500")
    parser.add_argument("--returns", default=str(zp.RETURNS), help="S&P 500 returns table")
    parser.add_argument("--out", default=None, help="default data/topology/<market>_zigzag.pkl")
    parser.add_argument("--processes", type=int, default=8)
    parser.add_argument("--linger", type=int, default=0,
                        help="keep each hyperedge for D days after it last appeared (reads --base; "
                             "writes <market>_zigzag_linger<D>.pkl, images copied from --base)")
    parser.add_argument("--base", default=None, help="existing <market>_zigzag.pkl for --linger / --grace")
    parser.add_argument("--min-patches", type=int, default=SET["min_patches"])
    parser.add_argument("--grace", type=int, default=None,
                        help="runs must end at most R patches before the latest (writes _m<M>g<R>)")
    args = parser.parse_args()
    ret = pd.read_parquet(args.returns) if args.market == "SP500" else rsr_returns(args.market)
    suffix = f"_linger{args.linger}" if args.linger else ""
    if args.grace is not None:
        suffix = f"_m{args.min_patches}g{args.grace}"
    args.out = args.out or str(ROOT / "data" / "topology" / f"{args.market.lower()}_zigzag{suffix}.pkl")
    if args.linger:
        args.base = args.base or str(ROOT / "data" / "topology" / f"{args.market.lower()}_zigzag.pkl")
        return linger(args)
    if args.grace is not None:
        args.base = args.base or str(ROOT / "data" / "topology" / f"{args.market.lower()}_zigzag.pkl")
        return recent(args, ret)
    started, days, groups, images = time.time(), [], [], []
    with Pool(args.processes) as pool:
        for i, (day, g, img) in enumerate(pool.imap(one_day, tasks(ret), chunksize=8)):
            days.append(day); groups.append(g); images.append(img)
            if i % 250 == 0:
                print(f"{day}: {len(g)} hyperedges ({time.time() - started:.0f}s)", flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as f:
        pickle.dump(dict(days=days, groups=groups, images=np.stack(images), settings=SET), f)
    sizes = [len(g) for gs in groups for g in gs]
    print(f"wrote {out}: {len(days)} days ({days[0]} to {days[-1]}), "
          f"{np.mean([len(g) for g in groups]):.1f} hyperedges/day, mean size {np.mean(sizes):.1f}, "
          f"{time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
