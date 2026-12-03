#!/usr/bin/env python3
"""Daily zigzag-topology hypergraphs for FinD3 (offline; history only).

    python tools/topology_hypergraphs.py                     # every trading day, 8 processes
    (needs dionysus, pandas, pyarrow; data/sp500_returns.parquet from zigzag_prototype.py)

For every trading day t with enough history it runs tools/zigzag_prototype.py's pipeline
on returns up to and including t: 15 patch graphs over the past 120 days (mutual top-5
correlations over 40 days), zigzag persistence of their clique complexes, and
  - hyperedges: groups of 3+ stocks linked in 5+ consecutive patches (tickers),
  - a 200-number topology vector: H0 and H1 zigzag persistence images (10 x 10 each).
FinD3 predicting day t+1 uses the entry of day t, its last input day.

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


def tasks(ret):
    need = SET["window"] + SET["corr_window"]
    for t in range(need - 1, len(ret)):
        hist = ret.iloc[t - need + 1:t + 1]
        hist = hist.loc[:, hist.notna().all()]
        yield hist.to_numpy(), list(hist.columns), str(ret.index[t].date())


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--returns", default=str(zp.RETURNS))
    parser.add_argument("--out", default=str(ROOT / "data" / "topology" / "sp500_zigzag.pkl"))
    parser.add_argument("--processes", type=int, default=8)
    args = parser.parse_args()
    ret = pd.read_parquet(args.returns)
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
