#!/usr/bin/env python3
"""Synthetic market: does zigzag persistence recover planted stock groups better than
single-window or similarity graphs?

    python tools/synthetic_topology.py                 (needs dionysus; see zigzag_prototype.py)

Market: N = 200 stocks in 20 planted groups of 10. Daily return of stock i in group g:
    r_it = m_t + a * f_gt + s * e_it            (market m, group factor f, own noise e; all N(0,1);
                                                 experiment 1 varies the group strength a, s = 1)
plus transient shocks: every `shock_every` days a random set of 8 stocks shares an extra
factor with loading `shock` for `shock_len` days, which looks like group structure but is not.
Experiment 2 also reassigns 30% of the stocks to new groups at day 450 (a regime change).

On evaluation days, each method sees only the past 160 days (as ZigHGNN) and returns groups:
  zigzag      ours: components of edges present in >= 5 consecutive patch graphs
              (15 patches of 8 days, mutual top-5 correlations over 40 days)
  one-window  components (3+ stocks) of the mutual top-5 graph of the latest 40 days only
  similarity  FinD3-style: each stock with its 9 most correlated stocks over the window
Score: pairs of stocks put together by the method vs pairs truly in the same group on that
day -> precision, recall, F1 (mean over days and 5 random markets).
Writes results/synthetic_topology.csv.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import zigzag_prototype as zp

ROOT = Path(__file__).resolve().parent.parent
N, G, WINDOW, PATCHES, CORR, K, MIN_PATCHES = 200, 20, 120, 15, 40, 5, 5


def simulate(rng, days, a, s, shock, shock_every, shock_len, switch_day=None, switch_frac=0.3):
    groups = np.repeat(np.arange(G), N // G)
    rng.shuffle(groups)
    member = np.tile(groups, (days, 1))                       # day x stock -> group
    if switch_day is not None:
        movers = rng.choice(N, int(switch_frac * N), replace=False)
        new = groups.copy()
        new[movers] = rng.integers(0, G, len(movers))
        member[switch_day:] = new
    f = rng.standard_normal((days, G))
    r = rng.standard_normal((days, 1)) + a * np.take_along_axis(f, member, axis=1) \
        + s * rng.standard_normal((days, N))
    for start in range(0, days, shock_every):
        who = rng.choice(N, 8, replace=False)
        stop = min(days, start + shock_len)
        r[start:stop, who] += shock * rng.standard_normal((stop - start, 1))
    return r, member


def methods(window):
    step = WINDOW // PATCHES
    ends = [CORR - 1 + step * (p + 1) for p in range(PATCHES)]
    graphs = [zp.knn_edges(window[e - CORR + 1:e + 1], K, mutual=True) for e in ends]
    out = {"zigzag": zp.hyperedges(graphs, MIN_PATCHES)}
    last = graphs[-1]
    parent = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for i, j in last:
        parent[find(i)] = find(j)
    comps = {}
    for v in list(parent):
        comps.setdefault(find(v), []).append(v)
    out["one-window"] = [c for c in comps.values() if len(c) >= 3]
    c = np.corrcoef(window[-WINDOW:].T)
    np.fill_diagonal(c, -np.inf)
    out["similarity"] = [[i, *np.argsort(-c[i])[:9]] for i in range(N)]
    return out, graphs


def pairs_of(groups):
    s = set()
    for g in groups:
        g = sorted(set(int(x) for x in g))
        s.update((g[x], g[y]) for x in range(len(g)) for y in range(x + 1, len(g)))
    return s


def score(found, truth_groups):
    p, t = pairs_of(found), pairs_of(truth_groups)
    tp = len(p & t)
    prec = tp / len(p) if p else np.nan
    rec = tp / len(t)
    f1 = 2 * prec * rec / (prec + rec) if p and prec + rec else 0.0
    return prec, rec, f1


def truth_at(member_row):
    return [np.flatnonzero(member_row == g) for g in range(G)]


def run(name, seeds, days, eval_days, **sim):
    rows = []
    for seed in range(seeds):
        r, member = simulate(np.random.default_rng(seed), days, **sim)
        for t in eval_days:
            window = r[t - WINDOW - CORR + 1:t + 1]
            found, _ = methods(window)
            truth = truth_at(member[t])
            for m, g in found.items():
                prec, rec, f1 = score(g, truth)
                rows.append(dict(experiment=name, seed=seed, day=t, method=m, precision=prec,
                                 recall=rec, f1=f1, groups=len(g)))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", type=int, default=5)
    args = parser.parse_args()
    tables = []
    print("Experiment 1: stable groups; group-factor strength a (own noise s = 1) and transient shocks")
    for a in (0.6, 1.0, 1.5):
        for shock in (0.0, 1.5):
            name = f"group strength a={a:g}, shocks {'on' if shock else 'off'}"
            t = run(name, args.seeds, 600, range(300, 600, 25), a=a, s=1.0, shock=shock,
                    shock_every=4, shock_len=8)
            tables.append(t)
            print(f"  {name}:  " + "  ".join(
                f"{m} F1 {g.f1.mean():.2f} (P {g.precision.mean():.2f}, R {g.recall.mean():.2f})"
                for m, g in t.groupby("method", sort=False)), flush=True)
    print("Experiment 2: 30% of stocks switch groups at day 450 (a=1, s=1, shocks on)")
    t = run("regime change", args.seeds, 800, range(400, 800, 10), a=1.0, s=1.0, shock=1.5,
            shock_every=4, shock_len=8, switch_day=450)
    tables.append(t)
    t["phase"] = pd.cut(t.day, [0, 449, 529, 609, 689, 800],
                        labels=["before", "0-80 days after", "80-160 after", "160-240 after", "240+ after"])
    print(t.pivot_table(index="phase", columns="method", values="f1", aggfunc="mean", observed=True)
          .round(2).to_string())
    out = ROOT / "results" / "synthetic_topology.csv"
    pd.concat(tables).to_csv(out, index=False)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
