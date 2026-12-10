#!/usr/bin/env python3
"""Month-end comparison of hyperedge constructions: market removal x patch graph rule.

    python tools/construction_compare.py                 # 4 sectors + the 79 stocks together
    (needs dionysus, pandas, pyarrow)

Runs tools/zigzag_prototype.py on the last trading day of each month, 2021-2025, for every
--residual (none, mean, beta) x --graph (mutual-knn, knn, threshold) and every universe:
  - SEMI, SOFT, HARD, UTIL (find3_prep_sp500.SECTORS), purity over GICS sub-industries;
  - ALL: the 79 sector stocks together, purity over our 4 sector labels.
Reports per universe and method (means over month-ends): patch-graph edges, hyperedges per
day, mean size, share of stocks covered, largest group, purity, purity of random groups of
the same sizes, and the gap (purity - random). Writes results/construction_compare.csv
(summary) and results/construction/<universe>_<residual>_<graph>.csv (per day); with --k other
than 5 both names end in _k<k>.
"""
import argparse
import subprocess
import sys
from itertools import product
from pathlib import Path

import pandas as pd

from find3_prep_sp500 import SECTORS

ROOT = Path(__file__).resolve().parent.parent
TOOLS = Path(__file__).resolve().parent
COLUMNS = ["edges_per_patch", "hyperedges", "hyperedge_size", "covered", "largest", "sector_purity",
           "random_purity"]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--residual", default="none,mean,beta")
    parser.add_argument("--graph", default="mutual-knn,knn,threshold")
    parser.add_argument("--universes", default=",".join([*SECTORS, "ALL"]))
    parser.add_argument("--start", default="2021-01-01")
    parser.add_argument("--end", default="2025-12-31")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--threshold", type=float, default=0.4)
    args = parser.parse_args()
    out_dir = ROOT / "results" / "construction"
    out_dir.mkdir(parents=True, exist_ok=True)
    labels = out_dir / "sector_labels.csv"
    pd.DataFrame([(t, s) for s, ts in SECTORS.items() for t in ts.split()],
                 columns=["Symbol", "label"]).to_csv(labels, index=False)
    rows = []
    for uni, res, graph in product(args.universes.split(","), args.residual.split(","), args.graph.split(",")):
        tickers = " ".join(SECTORS.values()) if uni == "ALL" else SECTORS[uni]
        tag = f"_k{args.k}" if args.k != 5 else ""
        out = out_dir / f"{uni}_{res}_{graph}{tag}.csv"
        cmd = [sys.executable, str(TOOLS / "zigzag_prototype.py"), "--days", "monthly",
               "--start", args.start, "--end", args.end, "--tickers", tickers,
               "--residual", res, "--graph", graph, "--k", str(args.k), "--threshold", str(args.threshold),
               "--labels", f"file:{labels}" if uni == "ALL" else "GICS Sub-Industry", "--out", str(out)]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
        day = pd.read_csv(out)
        row = dict(universe=uni, residual=res, graph=graph, k=args.k, days=len(day),
                   **day[COLUMNS].mean().round(3).to_dict())
        row["gap"] = round(row["sector_purity"] - row["random_purity"], 3)
        row["days_without_groups"] = int((day["hyperedges"] == 0).sum())
        rows.append(row)
        print(" ".join(f"{k}={v}" for k, v in row.items()), flush=True)
    table = pd.DataFrame(rows)
    tag = f"_k{args.k}" if args.k != 5 else ""
    table.to_csv(ROOT / "results" / f"construction_compare{tag}.csv", index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(table.to_string(index=False))


if __name__ == "__main__":
    main()
