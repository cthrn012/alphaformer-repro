#!/usr/bin/env python3
"""Build FinD3's input folder from the public NASDAQ/NYSE data of Feng et al. (RSR).

    git clone --depth 1 https://github.com/fulifeng/Temporal_Relational_Stock_Ranking data/rsr
    tar -xzf data/rsr/data/relation.tar.gz -C data/rsr
    .venv/bin/python tools/find3_prep.py --market NASDAQ

FinD3 (third_party/FinD3, CIKM'25) reads <root>/stock_sup/2013-01-01/<M>_<ticker>_1.csv
with a header (date, four moving averages, Close) and a prior hypergraph
<root>/stock_sup/relation/all/<M>_all_relation_train_mix.npy, an incidence matrix
(stocks x hyperedges). Neither is in its repo. This script makes both:

- CSVs: RSR's files (row index, MA5, MA10, MA20, MA30, Close; already scaled by the
  max over the whole period; -1234 marks missing days) with dates and a header added.
  Row i is trading day 30 + i of RSR's <M>_aver_line_dates.csv (2013-01-02 onwards).
- Hyperedges, as in the paper (E0 = E_dtw + E_industry + E_wiki):
  * "DTW": one hyperedge per stock, the stock and its 9 nearest stocks over the
    756 training days. FinD3's utils/dtw.py passes each whole series to fastdtw as a
    single point, which makes the DTW distance the Euclidean distance; we use that.
    By default only the close channel (see --dtw-channels).
  * Industry: one hyperedge per RSR industry, its member stocks.
  * Wiki: one hyperedge per stock with Wikidata links (RSR's first- and second-order
    relations): the stock and the stocks it is linked to.
  The authors' file has 2,212 (NASDAQ) / 6,423 (NYSE) hyperedges and was built in an
  unpublished way; ours has a different count. Our patched FinD3 reads the counts
  from the file.

--scaling train (write to another --out) removes a look-ahead in RSR's data: RSR divides
each stock by its maximum close over 2013-2017, test year included (its
preprocess/eod.py), so the inputs reveal how far each stock will still rise. With
--scaling train every stock is divided instead by its maximum close over the 756
training days (RSR's values times the ratio of the two maxima; returns are unchanged),
and the nearest-neighbour hyperedges are computed on those values. See
tools/rsr_leak_check.py.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
TRAIN_DAYS = 756   # FinD3's valid_index for NASDAQ/NYSE
DATE_OFFSET = 29   # RSR's first CSV row is line 30 of the dates file
FEATURES = ["ma5", "ma10", "ma20", "ma30", "Close"]


def nearest_hyperedges(series, k):
    """series: stocks x days. Column i = stock i and its k-1 nearest (Euclidean)."""
    sq = (series ** 2).sum(1)
    dist = sq[:, None] + sq[None, :] - 2 * series @ series.T
    np.fill_diagonal(dist, np.inf)
    inc = np.zeros((len(series), len(series)), dtype=np.float32)
    for i, row in enumerate(dist):
        inc[i, i] = 1
        inc[np.argsort(row, kind="stable")[:k - 1], i] = 1
    return inc


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--market", choices=["NASDAQ", "NYSE"], default="NASDAQ")
    parser.add_argument("--rsr", default=str(ROOT / "data" / "rsr"))
    parser.add_argument("--out", default=str(ROOT / "data" / "find3" / "NASDAQ_NYSE"))
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--scaling", choices=["rsr", "train"], default="rsr",
                        help="rsr: RSR's values (max over all years, leaks the test year); "
                             "train: each stock divided by its training-period max close")
    parser.add_argument("--dtw-channels", default="Close",
                        help="comma-separated features for the nearest-neighbour hyperedges")
    args = parser.parse_args()
    rsr, market = Path(args.rsr), args.market
    sup = Path(args.out) / "stock_sup"
    (sup / "2013-01-01").mkdir(parents=True, exist_ok=True)
    (sup / "relation" / "all").mkdir(parents=True, exist_ok=True)

    tickers_name = f"{market}_tickers_qualify_dr-0.98_min-5_smooth.csv"
    tickers = np.genfromtxt(rsr / "data" / tickers_name, dtype=str, delimiter="\t")
    (sup / tickers_name).write_text("\n".join(tickers) + "\n")
    dates = pd.read_csv(rsr / "data" / f"{market}_aver_line_dates.csv", header=None)[0]
    dates = pd.to_datetime(dates).dt.strftime("%Y-%m-%d").tolist()

    panel = []
    for ticker in tickers:
        raw = np.loadtxt(rsr / "data" / "2013-01-01" / f"{market}_{ticker}_1.csv", delimiter=",")
        if args.scaling == "train":
            present = np.abs(raw[:, 1:] + 1234) > 1e-8
            close = raw[:TRAIN_DAYS, 5]
            train_max = close[np.abs(close + 1234) > 1e-8].max()
            raw[:, 1:] = np.where(present, raw[:, 1:] / train_max, raw[:, 1:])
        frame = pd.DataFrame(raw[:, 1:], columns=FEATURES)
        frame.insert(0, "date", dates[DATE_OFFSET:DATE_OFFSET + len(frame)])
        frame.to_csv(sup / "2013-01-01" / f"{market}_{ticker}_1.csv", index=False,
                     float_format="%.6f")
        panel.append(raw[:TRAIN_DAYS, 1:])
    panel = np.stack(panel)                       # stocks x days x features
    panel[np.abs(panel + 1234) < 1e-8] = 1.0      # FinD3's missing-value fill
    print(f"{market}: {len(tickers)} stocks, {raw.shape[0]} days "
          f"({dates[DATE_OFFSET]} to {dates[DATE_OFFSET + raw.shape[0] - 1]})")

    blocks, counts = [], {}
    for name in args.dtw_channels.split(","):
        blocks.append(nearest_hyperedges(panel[:, :, FEATURES.index(name)], args.k))
        counts[f"dtw_{name}"] = blocks[-1].shape[1]
    industry = np.load(rsr / "relation" / "sector_industry" / f"{market}_industry_relation.npy")
    members = industry[:, :, :-1].max(1).astype(np.float32)   # last channel is a self-loop
    blocks.append(members[:, members.sum(0) >= 2])
    counts["industry"] = blocks[-1].shape[1]
    wiki = np.load(rsr / "relation" / "wikidata" / f"{market}_wiki_relation.npy")
    linked = wiki[:, :, :-1].max(2) > 0
    np.fill_diagonal(linked, False)
    linked = linked | linked.T
    has = np.flatnonzero(linked.any(1))
    edges = linked[:, has].astype(np.float32)
    edges[has, np.arange(len(has))] = 1
    blocks.append(edges)
    counts["wiki"] = edges.shape[1]

    incidence = np.concatenate(blocks, axis=1)
    out = sup / "relation" / "all" / f"{market}_all_relation_train_mix.npy"
    np.save(out, incidence)
    meta = dict(market=market, stocks=len(tickers), hyperedges=int(incidence.shape[1]),
                by_type=counts, k=args.k, dtw_channels=args.dtw_channels, scaling=args.scaling)
    (out.with_suffix(".json")).write_text(json.dumps(meta, indent=1))
    print(f"wrote {out}: {incidence.shape[0]} stocks x {incidence.shape[1]} hyperedges {counts}")


if __name__ == "__main__":
    main()
