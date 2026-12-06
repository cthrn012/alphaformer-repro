#!/usr/bin/env python3
"""Null control for ZigHGNN: random hyperedges with the same daily count and sizes.

    python tools/random_topo_file.py      -> data/topology/sp500_random.pkl

Each day keeps the zigzag file's group sizes but fills the groups with stocks drawn at
random (without replacement) from that day's universe: stocks with full returns over the
160 days ending that day, as in tools/zigzag_prototype.py. Images are copied unchanged, so
run it with TOPO_PARTS=edges (ablation D in tools/find3_ablations.sh).

Why: with disjoint hyperedges, HypergraphConv (D_v^-1 H D_e^-1 H^T X Theta) is exactly the
mean over each stock's group followed by a linear map, so the operator itself is cluster
pooling; the question is whether the zigzag groups carry information. Random groups of the
same sizes answer it together with ablation C (similarity + industry groups).
"""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def main():
    src = ROOT / "data" / "topology" / "sp500_zigzag.pkl"
    with open(src, "rb") as f:
        topo = pickle.load(f)
    ret = pd.read_parquet(ROOT / "data" / "sp500_returns.parquet")
    s = topo["settings"]
    span = s["window"] + s["corr_window"]
    full = ret.notna().astype(int).rolling(span).sum() == span     # full history ending that day
    rng = np.random.default_rng(0)
    groups = []
    for day, day_groups in zip(topo["days"], topo["groups"]):
        universe = np.array(full.columns[full.loc[pd.Timestamp(day)].to_numpy()])
        picks = rng.permutation(universe)
        out, at = [], 0
        for g in day_groups:
            out.append(list(picks[at:at + len(g)]))
            at += len(g)
        groups.append(out)
    out = dict(topo, groups=groups, settings=dict(s, null="random groups, zigzag sizes"))
    dst = ROOT / "data" / "topology" / "sp500_random.pkl"
    with open(dst, "wb") as f:
        pickle.dump(out, f)
    sizes = [len(g) for gs in groups for g in gs]
    print(f"wrote {dst}: {len(groups)} days, {len(sizes) / len(groups):.1f} groups/day, "
          f"mean size {np.mean(sizes):.1f}")


if __name__ == "__main__":
    main()
