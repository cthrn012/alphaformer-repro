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

--residual none|mean|beta, --graph mutual-knn|knn|threshold: how the patch graphs are built
(market removal before correlations; graph rule). Non-default choices add _<residual>_<graph>
to the file name. --market SEMI|SOFT|HARD|UTIL: a sector universe (find3_prep_sp500.SECTORS).

--min-patches M --grace R: hyperedges from edges with a run of >= M consecutive patches
that ended at most R patches before the latest (tools/tradeoff_sweep.py: R = 14, the
default rule, keeps old groups until they leave the window and adapts ~45 days slower
after a regime change). Topology images are copied from --base; writes
<market>_zigzag_m<M>g<R>.pkl. Only the patch graphs are recomputed (no zigzag).

--sliding 5: also per-patch sliding-window images (for patch p, the zigzag of the 5 patches
ending at p: 9 steps, 10 x 10 images; 4 extra patches of history before the window) and the
global image at one pixel per zigzag step (29 steps, 30 x 30), for the CNN topology encoder
(models/topo_hg.py --topo_mode global|sliding|both). Keys sliding_images (days x 15 x 2 x 10 x
10) and global_images (days x 2 x 30 x 30); groups and images are unchanged.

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
from find3_prep_sp500 import SECTORS

ROOT = Path(__file__).resolve().parent.parent
SET = dict(window=120, patches=15, corr_window=40, k=5, mutual=True, min_patches=5,
           residual="none", graph="mutual-knn", threshold=0.4)


def graphs_of(values, setting=SET):
    return zp.patch_graphs(values, setting["window"], setting["patches"], setting["corr_window"],
                           setting["k"], setting["graph"], setting["residual"], setting["threshold"])


def one_day(args):
    values, tickers, day, setting = args
    sw = setting.get("sliding", 0)
    if sw:   # SW - 1 extra patches before the window, so every patch gets a full sliding window
        step = setting["window"] // setting["patches"]
        extended = dict(setting, window=setting["window"] + step * (sw - 1),
                        patches=setting["patches"] + sw - 1)
        every = graphs_of(values, extended)
        graphs = every[sw - 1:]
    else:
        graphs = graphs_of(values, setting)
    (h0, h1), _, last = zp.zigzag(graphs, len(tickers))
    groups = [[tickers[i] for i in g] for g in zp.hyperedges(graphs, setting["min_patches"])]
    image = np.concatenate([zp.persistence_image(h0, last).ravel(), zp.persistence_image(h1, last).ravel()])
    if not sw:
        return day, groups, image.astype(np.float32)
    # global: the whole window, one pixel per zigzag step (axis 0..last, so last + 1 pixels)
    full = np.stack([zp.persistence_image(h0, last, grid=last + 1), zp.persistence_image(h1, last, grid=last + 1)])
    # sliding: for patch p, the zigzag of the SW patches ending at p (2 * SW - 1 steps)
    local = []
    for p in range(setting["patches"]):
        (b0, b1), _, end = zp.zigzag(every[p:p + sw], len(tickers))
        local.append(np.stack([zp.persistence_image(b0, end, grid=end + 1),
                               zp.persistence_image(b1, end, grid=end + 1)]))
    return day, groups, (image.astype(np.float32), full.astype(np.float32), np.stack(local).astype(np.float32))


def recent_day(args):
    values, tickers, day, m, grace, setting = args
    graphs = graphs_of(values, setting)
    return day, [[tickers[i] for i in g] for g in zp.components(zp.recent_edges(graphs, m, grace))]


def recent(args, ret):
    with open(args.base, "rb") as f:
        base = pickle.load(f)
    jobs = ((v, t, d, args.min_patches, args.grace, args.setting) for v, t, d in tasks(ret))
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


def tasks(ret, extra=0):
    need = SET["window"] + SET["corr_window"] + extra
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
    parser.add_argument("--market", choices=["SP500", "NASDAQ", "NYSE", *SECTORS], default="SP500",
                        help="sector markets (SEMI, SOFT, HARD, UTIL) use the S&P 500 returns of their stocks")
    parser.add_argument("--residual", choices=["none", "mean", "beta"], default=SET["residual"],
                        help="market removal before correlations (zigzag_prototype.market_residual)")
    parser.add_argument("--graph", choices=["mutual-knn", "knn", "threshold"], default=SET["graph"],
                        help="patch graph rule")
    parser.add_argument("--k", type=int, default=SET["k"])
    parser.add_argument("--threshold", type=float, default=SET["threshold"])
    parser.add_argument("--sliding", type=int, default=0, metavar="SW",
                        help="also store per-patch sliding-window images (zigzag over the SW patches "
                             "ending at each patch, (SW*2) x (SW*2) pixels) and the global image at one "
                             "pixel per step ((2P) x (2P)); writes <name>_sw<SW>.pkl. Z-GCNETs uses SW = 5")
    parser.add_argument("--returns", default=str(zp.RETURNS), help="S&P 500 returns table")
    parser.add_argument("--source", choices=["yahoo", "crsp"], default="yahoo",
                        help="sector markets: yahoo (today's members) or crsp (members as of --asof "
                             "from tools/wrds_sectors.py, delisted stocks included; file <market>_crsp_...)")
    parser.add_argument("--asof", default="2020-12-31", help="--source crsp: universe date")
    parser.add_argument("--crsp", default=str(ROOT / "data" / "crsp"), help="tools/wrds_sectors.py output")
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
    args.setting = dict(SET, residual=args.residual, graph=args.graph, k=args.k, threshold=args.threshold,
                        mutual=args.graph == "mutual-knn", min_patches=args.min_patches, market=args.market,
                        sliding=args.sliding)
    if args.source == "crsp":
        if args.market not in SECTORS:
            parser.error("--source crsp is for the sector markets")
        tag = args.asof.replace("-", "")
        members = pd.read_csv(Path(args.crsp) / f"members_{tag}.csv", dtype={"ticker": str})
        ret = pd.read_parquet(Path(args.crsp) / f"returns_{tag}.parquet")
        ret = ret[list(members.loc[members["sector"] == args.market, "ticker"])]
        args.setting.update(source="crsp", asof=args.asof)
    elif args.market in ("NASDAQ", "NYSE"):
        ret = rsr_returns(args.market)
    else:
        ret = pd.read_parquet(args.returns)
        if args.market in SECTORS:
            ret = ret[SECTORS[args.market].split()]
    suffix = f"_linger{args.linger}" if args.linger else ""
    if args.residual != "none" or args.graph != "mutual-knn" or args.k != SET["k"]:
        suffix += f"_{args.residual}_{args.graph}" + (f"_k{args.k}" if args.k != SET["k"] else "")
    if args.sliding:
        suffix += f"_sw{args.sliding}"
    if args.grace is not None:
        suffix = f"_m{args.min_patches}g{args.grace}"
    name = args.market.lower() + ("_crsp" if args.source == "crsp" else "")
    args.out = args.out or str(ROOT / "data" / "topology" / f"{name}_zigzag{suffix}.pkl")
    if args.linger:
        args.base = args.base or str(ROOT / "data" / "topology" / f"{args.market.lower()}_zigzag.pkl")
        return linger(args)
    if args.grace is not None:
        args.base = args.base or str(ROOT / "data" / "topology" / f"{args.market.lower()}_zigzag.pkl")
        return recent(args, ret)
    started, days, groups, images, fulls, locals_ = time.time(), [], [], [], [], []
    extra = (SET["window"] // SET["patches"]) * (args.sliding - 1) if args.sliding else 0
    with Pool(args.processes) as pool:
        jobs = ((v, t, d, args.setting) for v, t, d in tasks(ret, extra))
        for i, (day, g, img) in enumerate(pool.imap(one_day, jobs, chunksize=8)):
            if args.sliding:
                img, full, local = img
                fulls.append(full); locals_.append(local)
            days.append(day); groups.append(g); images.append(img)
            if i % 250 == 0:
                print(f"{day}: {len(g)} hyperedges ({time.time() - started:.0f}s)", flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as f:
        record = dict(days=days, groups=groups, images=np.stack(images), settings=args.setting)
        if args.sliding:   # days x 2 x G x G and days x patches x 2 x g x g (H0, H1 channels)
            record.update(global_images=np.stack(fulls), sliding_images=np.stack(locals_))
        pickle.dump(record, f, protocol=4)
    sizes = [len(g) for gs in groups for g in gs]
    print(f"wrote {out}: {len(days)} days ({days[0]} to {days[-1]}), "
          f"{np.mean([len(g) for g in groups]):.1f} hyperedges/day, mean size {np.mean(sizes):.1f}, "
          f"{time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
