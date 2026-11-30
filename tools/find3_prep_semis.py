#!/usr/bin/env python3
"""Build FinD3's input folder from the 10 semiconductor stocks' 5-minute bars.

    .venv/bin/python tools/find3_prep_semis.py      # bars from ~/Documents/semis-research

Market name SEMIS5M, same layout as tools/find3_prep_sp500.py builds for SP500:

- <out>/stock_sup/2013-01-01/SEMIS5M_<ticker>_1.csv: bar start (New York time),
  MA5, MA10, MA20, MA30 (in bars) and close, each stock divided by its maximum close
  over the training period; -1234 marks missing bars and the first 29 bars, where
  MA30 is undefined. Regular-hours bars only (78 a day), as in semis-research.
- <out>/stock_sup/SEMIS5M_split.json: bar counts for FinD3's patched loader.
  Default split: train 2024-11-01 to 2025-08-31, validation 2025-09-01 to
  2025-12-31, test from 2026-01-01, so the test period is the one the semis
  baselines use.
- <out>/stock_sup/relation/all/SEMIS5M_all_relation_train_mix.npy, hyperedges:
  * nearest neighbours: each stock and its 3 nearest stocks (Euclidean distance of
    the training-period close, which is what FinD3's DTW code computes);
  * industry: one hyperedge per GICS sub-industry with 2+ members (chip makers vs
    equipment makers), from data/sp500_yahoo/gics.csv.

Targets (5, 15 or 60 minutes ahead) are set when training, with run.py --horizon.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from find3_prep import FEATURES, nearest_hyperedges

ROOT = Path(__file__).resolve().parent.parent
MARKET = "SEMIS5M"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--bars", default="~/Documents/semis-research/data/bars_5min.parquet")
    parser.add_argument("--gics", default=str(ROOT / "data" / "sp500_yahoo" / "gics.csv"))
    parser.add_argument("--out", default=str(ROOT / "data" / "find3" / MARKET))
    parser.add_argument("--train", default="2024-11-01:2025-08-31")
    parser.add_argument("--valid", default="2025-09-01:2025-12-31")
    parser.add_argument("--test", default="2026-01-01:2026-12-31")
    parser.add_argument("--k", type=int, default=4, help="stocks per nearest-neighbour hyperedge")
    args = parser.parse_args()
    sup = Path(args.out) / "stock_sup"
    (sup / "2013-01-01").mkdir(parents=True, exist_ok=True)
    (sup / "relation" / "all").mkdir(parents=True, exist_ok=True)
    train, valid, test = (getattr(args, p).split(":") for p in ("train", "valid", "test"))

    bars = pd.read_parquet(Path(args.bars).expanduser())
    bars["t"] = pd.to_datetime(bars["bar_start"]).dt.tz_convert("America/New_York").dt.tz_localize(None)
    close = bars.pivot(index="t", columns="symbol", values="close").sort_index()
    close = close.loc[train[0]:pd.Timestamp(test[1]) + pd.Timedelta(days=1)]
    tickers = sorted(close.columns)
    times = close.index
    train_end = pd.Timestamp(train[1]) + pd.Timedelta(days=1)
    in_train = times < train_end

    panel = []
    for ticker in tickers:
        own = close[ticker].dropna()                   # moving averages over the stock's own bars
        feats = pd.concat([own.rolling(w).mean() for w in (5, 10, 20, 30)] + [own], axis=1)
        feats.columns = FEATURES
        feats = feats.reindex(times) / own[own.index < train_end].max()
        panel.append(feats.loc[in_train, "Close"].ffill().bfill().to_numpy())
        out = feats.fillna(-1234.0)
        out.insert(0, "date", times.strftime("%Y-%m-%d %H:%M:%S"))
        out.to_csv(sup / "2013-01-01" / f"{MARKET}_{ticker}_1.csv", index=False, float_format="%.6f")
    (sup / f"{MARKET}_tickers_qualify_dr-0.98_min-5_smooth.csv").write_text("\n".join(tickers) + "\n")
    split = dict(trade_dates=len(times),
                 valid_index=int((times < pd.Timestamp(valid[0])).sum()),
                 test_index=int((times < pd.Timestamp(test[0])).sum()))
    (sup / f"{MARKET}_split.json").write_text(json.dumps(split))

    blocks, counts = [nearest_hyperedges(np.stack(panel), args.k)], {}
    counts["nearest_close"] = blocks[0].shape[1]
    gics = pd.read_csv(args.gics).set_index("Symbol")["GICS Sub-Industry"].reindex(tickers)
    for name, members in gics.groupby(gics).groups.items():
        if len(members) >= 2:
            col = np.zeros(len(tickers), dtype=np.float32)
            col[[tickers.index(t) for t in members]] = 1
            blocks.append(col[:, None])
            counts[name] = len(members)
    incidence = np.concatenate(blocks, axis=1)
    np.save(sup / "relation" / "all" / f"{MARKET}_all_relation_train_mix.npy", incidence)

    days = pd.Series(times.date)
    meta = dict(stocks=len(tickers), tickers=tickers, bars=len(times), days=int(days.nunique()),
                first_bar=str(times[0]), last_bar=str(times[-1]), split=split,
                bars_per_day=float(days.value_counts().median()),
                train=train, valid=valid, test=test, hyperedges=int(incidence.shape[1]),
                by_type=counts, k=args.k,
                missing_bars={t: int(close[t].isna().sum()) for t in tickers if close[t].isna().any()})
    (Path(args.out) / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
