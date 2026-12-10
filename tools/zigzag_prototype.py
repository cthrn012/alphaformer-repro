#!/usr/bin/env python3
"""Feasibility prototype: zigzag persistence over a sequence of historical stock graphs.

    python tools/zigzag_prototype.py --days monthly --mutual      # end of each month
    python tools/zigzag_prototype.py --days 2020-02-28,2020-03-20 --mutual
    (needs: pip install dionysus pandas pyarrow; e.g. .venv-find3/bin/pip install ...)

Findings (Dec 2026, 179 month-ends 2012-2026, --mutual): 0.2-0.4 s per day; about 35
hyperedges a day of 6-9 stocks, 81% of members in the group's main GICS sector vs 37% for
random groups; long-lived clusters fall in the March 2020 crash (20 -> 6) and recover.
Plain k-NN (without --mutual) links the whole market into one component.

For a day t it uses only returns up to t (offline, no look-ahead):

1. Patches: the 120 trading days up to t split into P = 15 patches of 8 days. For each
   patch p, a stock graph G^p: each stock linked to its k = 5 most correlated stocks
   (daily returns over the `--corr-window` = 40 days ending at the patch's last day).
   Stocks with a missing return in the 120 + 40 days are left out.
2. Zigzag: G^1 c G^1 u G^2 > G^2 c ... > G^P, each graph taken as its clique complex up
   to triangles, so H0 (clusters) and H1 (loops) are tracked through time (dionysus).
3. Compression: the H0 and H1 barcodes as persistence images (birth x lifetime grid,
   Gaussian-smoothed), a fixed-size vector per day.
4. Hyperedges: the connected components (3+ stocks) of the edges present in at least
   `--min-patches` consecutive patches, i.e. groups that stay linked through time (the
   long H0 bars). Checked against GICS sectors: the share of members in the group's
   most common sector, against random groups of the same sizes.

Prints per day: stocks, simplices, zigzag time, bar counts and lengths, hyperedges, sector
purity; writes results/zigzag_prototype.csv and results/zigzag_images.npz.
Input: a returns table (date x ticker) from tools/zigzag_prototype.py --build-returns,
which reads data/sp500_yahoo/csv on the Mac; copy that file to the server.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RETURNS = ROOT / "data" / "sp500_returns.parquet"


def build_returns():
    frames = {}
    src = ROOT / "data" / "sp500_yahoo"
    for t in (src / "members.txt").read_text().split():
        px = pd.read_csv(src / "csv" / f"{t}.csv", index_col="date", parse_dates=["date"])["close"]
        frames[t] = px.pct_change(fill_method=None)
    ret = pd.DataFrame(frames).sort_index().iloc[1:]
    ret.to_parquet(RETURNS)
    print(f"wrote {RETURNS}: {ret.shape[0]} days x {ret.shape[1]} stocks, "
          f"{ret.index[0].date()} to {ret.index[-1].date()}")


def knn_edges(window, k, mutual=False):
    """Edges {i, j} where j is among i's k most correlated stocks (and, if mutual, i among j's)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        c = np.corrcoef(window.T)
    c = np.nan_to_num(c, nan=-1.0)          # a flat price (zero variance) links to nothing
    np.fill_diagonal(c, -np.inf)
    nn = np.argsort(-c, axis=1)[:, :k]
    edges = {(i, j) for i in range(len(c)) for j in nn[i] if i != j}
    if mutual:
        edges = {(i, j) for i, j in edges if (j, i) in edges}
    return {(min(i, j), max(i, j)) for i, j in edges}


def market_residual(window, mode="none"):
    """Remove the market from a (days x stocks) return window before correlations.
    none: unchanged. mean: subtract the universe's average return each day.
    beta: regress each stock on that average over the window (past days only) and keep
    the residual, so a high-beta stock is not linked to others just for overreacting."""
    if mode == "none":
        return window
    m = window.mean(axis=1, keepdims=True)
    if mode == "mean":
        return window - m
    if mode == "beta":
        mc, wc = m - m.mean(), window - window.mean(axis=0, keepdims=True)
        beta = (mc * wc).sum(axis=0) / max(float((mc ** 2).sum()), 1e-12)
        return wc - mc * beta
    raise ValueError(f"unknown residual mode {mode}")


def threshold_edges(window, threshold):
    """Edges {i, j} with correlation >= threshold."""
    with np.errstate(invalid="ignore", divide="ignore"):
        c = np.nan_to_num(np.corrcoef(window.T), nan=-1.0)
    i, j = np.where(np.triu(c, 1) >= threshold)
    return set(zip(i.tolist(), j.tolist()))


def build_graph(window, graph="mutual-knn", k=5, threshold=0.4):
    """One patch graph: mutual-knn (paper), knn, or threshold on correlation."""
    if graph == "mutual-knn":
        return knn_edges(window, k, mutual=True)
    if graph == "knn":
        return knn_edges(window, k, mutual=False)
    if graph == "threshold":
        return threshold_edges(window, threshold)
    raise ValueError(f"unknown graph rule {graph}")


def patch_graphs(values, window=120, patches=15, corr_window=40, k=5, graph="mutual-knn",
                 residual="none", threshold=0.4):
    """The P patch graphs of a (window + corr_window) x stocks return block; each uses the
    corr_window days ending at its patch's last day, with the market removed per window."""
    step = window // patches
    ends = [corr_window - 1 + step * (p + 1) for p in range(patches)]
    return [build_graph(market_residual(values[e - corr_window + 1:e + 1], residual), graph, k, threshold)
            for e in ends]


def triangles(edges):
    adj = {}
    for i, j in edges:
        adj.setdefault(i, set()).add(j)
        adj.setdefault(j, set()).add(i)
    return {(i, j, l) for i, j in edges for l in adj[i] & adj[j] if l > j}


def zigzag(graphs, n):
    """dionysus zigzag over G1 c G1uG2 > G2 ... ; returns H0, H1 bars in step units."""
    import dionysus as d
    steps = []
    for p, g in enumerate(graphs):
        steps.append(g)
        if p + 1 < len(graphs):
            steps.append(g | graphs[p + 1])
    presence = {}
    for s, edges in enumerate(steps):
        for simplex in list(edges) + list(triangles(edges)):
            presence.setdefault(simplex, []).append(s)
    simplices, times = [[v] for v in range(n)], [[0] for _ in range(n)]
    for simplex, at in presence.items():
        t, prev = [], None
        for s in at:                       # intervals of consecutive steps
            if prev is None or s != prev + 1:
                if prev is not None:
                    t.append(prev + 1)
                t.append(s)
            prev = s
        if prev + 1 < len(steps):
            t.append(prev + 1)
        simplices.append(list(simplex))
        times.append(t)
    order = sorted(range(len(simplices)), key=lambda i: (times[i][0], len(simplices[i])))
    f = d.Filtration([simplices[i] for i in order])
    _, dgms, _ = d.zigzag_homology_persistence(f, [times[i] for i in order])
    last = len(steps)
    bars = [np.array([(p.birth, min(p.death, last)) for p in dgm]).reshape(-1, 2)
            for dgm in dgms[:2]]
    while len(bars) < 2:
        bars.append(np.zeros((0, 2)))
    return bars, len(simplices), last


def persistence_image(bars, last, grid=10, sigma=1.0):
    img = np.zeros((grid, grid))
    if len(bars):
        ax = np.linspace(0, last, grid)
        for b, dth in bars:
            life = dth - b
            img += np.exp(-((ax[:, None] - b) ** 2 + (ax[None, :] - life) ** 2) / (2 * sigma ** 2)) * life
    return img


def persistent_edges(graphs, min_patches):
    """Edges present in >= min_patches consecutive patch graphs."""
    run, best = {}, {}
    for g in graphs:
        run = {e: run.get(e, 0) + 1 for e in g}
        for e, r in run.items():
            best[e] = max(best.get(e, 0), r)
    return [e for e, r in best.items() if r >= min_patches]


def recent_edges(graphs, min_patches, grace):
    """Edges with a run of >= min_patches consecutive patches that ended at most `grace`
    patches before the latest one. grace = len(graphs) - 1 equals persistent_edges (a run
    anywhere in the window); grace = 0 keeps only runs still alive in the latest patch."""
    run, last = {}, {}
    for p, g in enumerate(graphs):
        run = {e: run.get(e, 0) + 1 for e in g}
        for e, r in run.items():
            if r >= min_patches:
                last[e] = p
    return [e for e, p in last.items() if p >= len(graphs) - 1 - grace]


def hyperedges(graphs, min_patches):
    """Components (3+ stocks) of edges present in >= min_patches consecutive patches."""
    return components(persistent_edges(graphs, min_patches))


def components(keep):
    """Connected components with 3+ nodes of an edge list."""
    parent = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for i, j in keep:
        parent[find(i)] = find(j)
    groups = {}
    for v in list(parent):
        groups.setdefault(find(v), []).append(v)
    return [g for g in groups.values() if len(g) >= 3]


def purity(groups, sectors, rng, n_random=200):
    if not groups:
        return np.nan, np.nan
    real = np.mean([sectors[g].value_counts().iloc[0] / len(g) for g in groups])
    pool = np.arange(len(sectors))
    rand = np.mean([np.mean([sectors[rng.choice(pool, len(g), replace=False)].value_counts().iloc[0] / len(g)
                             for g in groups]) for _ in range(n_random // 20)])
    return real, rand


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--build-returns", action="store_true")
    parser.add_argument("--returns", default=str(RETURNS))
    parser.add_argument("--gics", default=str(ROOT / "data" / "sp500_yahoo" / "gics.csv"))
    parser.add_argument("--days", default="monthly",
                        help="'monthly' (last trading day of each month) or comma-separated dates")
    parser.add_argument("--start", default="2012-01-01")
    parser.add_argument("--window", type=int, default=120)
    parser.add_argument("--patches", type=int, default=15)
    parser.add_argument("--corr-window", type=int, default=40)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--min-patches", type=int, default=5)
    parser.add_argument("--limit", type=int, default=0, help="only the first N days (timing)")
    parser.add_argument("--residual", choices=["none", "mean", "beta"], default="none",
                        help="market removal before correlations (see market_residual)")
    parser.add_argument("--graph", choices=["mutual-knn", "knn", "threshold"], default=None,
                        help="patch graph rule (default: mutual-knn with --mutual, else knn)")
    parser.add_argument("--threshold", type=float, default=0.4, help="correlation cut for --graph threshold")
    parser.add_argument("--mutual", action="store_true", help="same as --graph mutual-knn")
    parser.add_argument("--tickers", default="", help="space/comma-separated universe (default: all stocks)")
    parser.add_argument("--labels", default="GICS Sector",
                        help="purity labels: a gics.csv column, or 'file:<csv with Symbol,label>'")
    parser.add_argument("--end", default=None, help="last day (default: last in the returns table)")
    parser.add_argument("--out", default=str(ROOT / "results" / "zigzag_prototype.csv"))
    args = parser.parse_args()
    if args.build_returns:
        return build_returns()
    ret = pd.read_parquet(args.returns)
    if args.tickers:
        ret = ret[args.tickers.replace(",", " ").split()]
    graph_rule = args.graph or ("mutual-knn" if args.mutual else "knn")
    if args.labels.startswith("file:"):
        gics = pd.read_csv(args.labels[5:]).set_index("Symbol").iloc[:, 0]
    else:
        gics = pd.read_csv(args.gics).set_index("Symbol")[args.labels]
    dates = ret.index[ret.index >= pd.Timestamp(args.start)]
    if args.end:
        dates = dates[dates <= pd.Timestamp(args.end)]
    if args.days == "monthly":
        days = pd.Series(dates, index=dates).groupby(dates.to_period("M")).max().tolist()
    else:
        days = [dates[dates <= pd.Timestamp(d)][-1] for d in args.days.split(",")]
    if args.limit:
        days = days[:args.limit]
    step = args.window // args.patches
    rng = np.random.default_rng(0)
    rows, images = [], {}
    for day in days:
        t = ret.index.get_loc(day)
        hist = ret.iloc[t - args.window - args.corr_window + 1:t + 1]
        hist = hist.loc[:, hist.notna().all()]               # stocks with full history
        values, tickers = hist.to_numpy(), hist.columns
        graphs = patch_graphs(values, args.window, args.patches, args.corr_window, args.k, graph_rule,
                              args.residual, args.threshold)
        t0 = time.time()
        (h0, h1), n_simplices, last = zigzag(graphs, len(tickers))
        seconds = time.time() - t0
        groups = hyperedges(graphs, args.min_patches)
        sectors = gics.reindex(tickers).fillna("?").reset_index(drop=True)
        pure, rand = purity(groups, sectors, rng)
        life0, life1 = h0[:, 1] - h0[:, 0], h1[:, 1] - h1[:, 0]
        row = dict(day=str(day.date()), stocks=len(tickers), simplices=n_simplices,
                   zigzag_s=round(seconds, 2), h0_bars=len(h0), h0_long=int((life0 >= last / 2).sum()),
                   h1_bars=len(h1), h1_long=int((life1 >= 4).sum()), h1_mean_life=life1.mean() if len(h1) else 0,
                   edges_per_patch=np.mean([len(g) for g in graphs]),
                   hyperedges=len(groups), hyperedge_size=np.mean([len(g) for g in groups]) if groups else 0,
                   covered=sum(len(g) for g in groups) / len(tickers),
                   largest=max((len(g) for g in groups), default=0),
                   sector_purity=pure, random_purity=rand)
        rows.append(row)
        images[row["day"]] = np.stack([persistence_image(h0, last), persistence_image(h1, last)])
        print(" ".join(f"{k}={v:.2f}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)
    table = pd.DataFrame(rows)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(out, index=False)
    np.savez_compressed(out.with_name(out.stem.replace("zigzag_prototype", "zigzag_images") + ".npz"), **images)
    print("\nsummary (mean over days):")
    print(table.drop(columns="day").mean().round(3).to_string())
    print(f"wrote {out} and results/zigzag_images.npz")


if __name__ == "__main__":
    main()
