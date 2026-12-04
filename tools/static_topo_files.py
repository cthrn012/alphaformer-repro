#!/usr/bin/env python3
"""Ablation C: FinD3's own prior hyperedges in the topology module's file format.

    python tools/static_topo_files.py                    # every data/find3/SP500_test* window

For each rolling window it reads the prior hypergraph FinD3 would use
(stock_sup/relation/all/SP500_all_relation_train_mix.npy: each stock with its 9 nearest
stocks by training-period close, plus GICS sub-industries) and writes it as one static
hypergraph, valid for every day, to data/topology/sp500_static_<window>.pkl (e.g.
sp500_static_test2019.pkl). Run with TOPO_PARTS=edges, this is the topology module's
hypergraph learning on FinD3's similarity groups instead of the zigzag groups, which
separates "topology-built groups" from "replacing EHA with a lighter module".
"""
import glob
import pickle
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def main():
    out_dir = ROOT / "data" / "topology"
    out_dir.mkdir(parents=True, exist_ok=True)
    for folder in sorted(glob.glob(str(ROOT / "data" / "find3" / "SP500_test*"))):
        sup = Path(folder) / "stock_sup"
        tickers = np.genfromtxt(sup / "SP500_tickers_qualify_dr-0.98_min-5_smooth.csv", dtype=str)
        incidence = np.load(sup / "relation" / "all" / "SP500_all_relation_train_mix.npy")
        groups = [list(tickers[incidence[:, e] > 0]) for e in range(incidence.shape[1])]
        groups = [g for g in groups if len(g) >= 2]
        variant = Path(folder).name.split("SP500_")[-1]
        out = out_dir / f"sp500_static_{variant}.pkl"
        with open(out, "wb") as f:
            pickle.dump(dict(days=["1990-01-01"], groups=[groups], images=np.zeros((1, 200), np.float32),
                             settings=dict(source=str(sup), static=True)), f)
        print(f"{out.name}: {len(groups)} hyperedges, mean size {np.mean([len(g) for g in groups]):.1f}")


if __name__ == "__main__":
    main()
