#!/usr/bin/env python3
"""Stability vs adaptivity of zigzag hyperedges, as a function of the required persistence m.

    python tools/tradeoff_sweep.py            (numpy + pandas only; a few minutes)

Hyperedges are components of edges present in >= m consecutive patch graphs (15 patches of
s = 8 days, mutual top-5 correlations over w = 40 days), as in ZigHGNN. Two synthetic tests,
same market as tools/synthetic_topology.py (200 stocks, 20 groups of 10, a = 1, s = 1):

A. Transient shocks. Every 200 days a random set of 8 stocks shares an extra factor
   (loading 1.5) for L days. Pickup(L, m) = largest share, over the days after the shock,
   of the shock's false pairs (shocked stocks from different true groups) that sit in one
   hyperedge. L_max(m) = longest shock with pickup below 0.5 (the shock is rejected).
B. Regime change. 30% of stocks move to new groups at day T. F1 of hyperedge pairs against
   the current true groups, daily. Delay(m) = days after T until F1 is back to 90% of its
   level before T.

Prediction: one more required patch costs one patch length of delay and buys one patch
length of rejected shock, so delay(m) - L_max(m) stays roughly constant (no free lunch).
Grace r: a run of >= m patches counts only if it ended at most r patches before the latest
(r = 14 is ZigHGNN's rule; r = 0 keeps only bars still alive). Seeds run as separate
processes; --summarize pools their CSVs. Writes results/tradeoff_sweep_s<seeds>.csv.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import zigzag_prototype as zp
from synthetic_topology import N, G, PATCHES, WINDOW, CORR, K, pairs_of, score, truth_at

ROOT = Path(__file__).resolve().parent.parent
STEP = WINDOW // PATCHES


def market(rng, days, a=1.0, shocks=(), switch_day=None, switch_frac=0.3, load=1.5):
    groups = np.repeat(np.arange(G), N // G)
    rng.shuffle(groups)
    member = np.tile(groups, (days, 1))
    if switch_day is not None:
        movers = rng.choice(N, int(switch_frac * N), replace=False)
        new = groups.copy()
        new[movers] = (groups[movers] + rng.integers(1, G, len(movers))) % G   # really move
        member[switch_day:] = new
    f = rng.standard_normal((days, G))
    r = rng.standard_normal((days, 1)) + a * np.take_along_axis(f, member, axis=1) \
        + rng.standard_normal((days, N))
    events = []
    for start, length in shocks:
        who = rng.choice(N, 8, replace=False)
        r[start:start + length, who] += load * rng.standard_normal((length, 1))
        events.append((start, length, who))
    return r, member, events


def daily_graphs(r, days):
    """Patch graph ending at each day e (cached: day t uses the graphs ending t, t-8, ...)."""
    return {e: zp.knn_edges(r[e - CORR + 1:e + 1], K, mutual=True) for e in days}


def hyperedges_at(graphs, t, m, grace):
    patches = [graphs[t - STEP * (PATCHES - 1 - p)] for p in range(PATCHES)]
    return zp.components(zp.recent_edges(patches, m, grace))


def shock_test(seeds, lengths, configs):
    rows = []
    for seed in seeds:
        for L in lengths:
            starts = list(range(300, 300 + 200 * 4, 200))
            days = starts[-1] + 200
            r, member, events = market(np.random.default_rng(1000 * seed + L), days,
                                       shocks=[(s, L) for s in starts])
            need = {e for s in starts for t in range(s, s + L + CORR + WINDOW)
                    for e in range(t - STEP * (PATCHES - 1), t + 1, STEP)}
            graphs = daily_graphs(r, sorted(need))
            for start, length, who in events:
                g = member[start]
                false = {(min(i, j), max(i, j)) for i in who for j in who if i < j and g[i] != g[j]}
                for m, grace in configs:
                    worst = max(len(false & pairs_of(hyperedges_at(graphs, t, m, grace))) / len(false)
                                for t in range(start, start + L + CORR + WINDOW // 2, 2))
                    rows.append(dict(test="shock", seed=seed, L=L, m=m, grace=grace, pickup=worst))
            print(f"  shocks L={L} seed {seed} done", flush=True)
    return pd.DataFrame(rows)


def switch_test(seeds, configs, T=450, after=220):
    rows = []
    for seed in seeds:
        r, member, _ = market(np.random.default_rng(seed), T + after + 1, switch_day=T)
        days = range(T - 40, T + after)
        need = {e for t in days for e in range(t - STEP * (PATCHES - 1), t + 1, STEP)}
        graphs = daily_graphs(r, sorted(need))
        for t in days:
            truth = truth_at(member[t])
            for m, grace in configs:
                _, _, f1 = score(hyperedges_at(graphs, t, m, grace), truth)
                rows.append(dict(test="switch", seed=seed, day=t - T, m=m, grace=grace, f1=f1))
        print(f"  switch seed {seed} done", flush=True)
    return pd.DataFrame(rows)


LENGTHS = [4, 8, 16, 24, 32, 40, 48, 64, 80]


def summarize(table):
    shock, switch = table[table.test == "shock"], table[table.test == "switch"]
    pick = shock.groupby(["m", "grace", "L"]).pickup.mean().unstack()
    curve = switch.groupby(["m", "grace", "day"]).f1.mean().unstack()
    rows = []
    for (m, grace), rec_all in curve.iterrows():
        before = rec_all.loc[-40:-1].mean()
        rec = rec_all.loc[0:]
        # recovered = first day from which F1 stays >= 90% of its level before T for 10 days
        delay = next((d for d in rec.index if (rec.loc[d:d + 9] >= 0.9 * before).all()), np.nan)
        rejected = [L for L in LENGTHS if pick.loc[(m, grace), L] < 0.5]
        rows.append(dict(m=m, grace=grace, f1_before=round(before, 2),
                         f1_min_after=round(rec.min(), 2), delay_days=delay,
                         longest_rejected_shock=max(rejected) if rejected else 0,
                         pickup_L16=round(pick.loc[(m, grace), 16], 2),
                         pickup_L32=round(pick.loc[(m, grace), 32], 2)))
    return pd.DataFrame(rows).set_index(["m", "grace"])


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", default="0,1,2", help="comma-separated market seeds")
    parser.add_argument("--m", default="2,3,4,5,6,7")
    parser.add_argument("--grace", default="0,1,2,4,14",
                        help="patches a run may have ended before the latest; 14 = ZigHGNN")
    parser.add_argument("--summarize", nargs="*", help="only summarise these CSVs")
    args = parser.parse_args()
    if args.summarize:
        table = pd.concat(pd.read_csv(f) for f in args.summarize)
        print(f"seeds: {sorted(table.seed.unique())}")
        print(summarize(table).to_string())
        return
    seeds = [int(x) for x in args.seeds.split(",")]
    configs = [(int(m), int(g)) for m in args.m.split(",") for g in args.grace.split(",")]
    print("A. transient shocks")
    shock = shock_test(seeds, LENGTHS, configs)
    print("B. regime change")
    switch = switch_test(seeds, configs)
    out = ROOT / "results" / f"tradeoff_sweep_s{'_'.join(map(str, seeds))}.csv"
    table = pd.concat([shock, switch])
    table.to_csv(out, index=False)
    print(summarize(table).to_string())
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
