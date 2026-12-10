#!/usr/bin/env python3
"""Build FinD3's input folder for our S&P 500 data (FinD3's protocol, our stocks).

    .venv/bin/python tools/find3_prep_sp500.py            # train 2021-23, valid 2024, test 2025
    .venv/bin/python tools/find3_prep_sp500.py --sectors  # the 4 sector universes (SECTORS below)

Same format as tools/find3_prep.py builds for NASDAQ/NYSE, market name SP500:

- <out>/stock_sup/2013-01-01/SP500_<ticker>_1.csv: date, MA5, MA10, MA20, MA30, Close.
  (FinD3's default data_path is ".../2013-01-01"; the folder name is only a path.)
  Prices are Yahoo's split- and dividend-adjusted closes (data/sp500_yahoo/csv).
  Moving averages use the full history, so they are defined from the first day.
  Each stock is divided by its maximum close over the training years. RSR used
  the maximum over all years, which leaks the future; ratios, and so returns, are
  unaffected. Missing days are -1234, as in RSR.
- Stocks: today's S&P 500 members with prices on at least 98% of the days (RSR's
  rule), so stocks listed after the start of training are dropped.
- <out>/stock_sup/SP500_split.json: day counts for FinD3's loader (patched to read it).
- <out>/stock_sup/relation/all/SP500_all_relation_train_mix.npy, hyperedges:
  * nearest neighbours: each stock and its 9 nearest stocks by Euclidean distance
    of the training-period close (what FinD3's DTW code computes);
  * industry: one hyperedge per GICS sub-industry (or sector) with 2+ members,
    from Wikipedia's S&P 500 table (data/sp500_yahoo/gics.csv);
  * no Wikidata relations yet.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from find3_prep import FEATURES, nearest_hyperedges

ROOT = Path(__file__).resolve().parent.parent
MARKET = "SP500"

# Sector universes of ~20 stocks with full price history (Dec 2026 plan), each its own market.
SECTORS = {
    "SEMI": "NVDA AMD AVGO INTC QCOM TXN ADI MU MRVL MCHP MPWR NXPI ON SWKS AMAT LRCX KLAC TER FSLR",
    "SOFT": "MSFT GOOGL AMZN META ORCL CDNS SNPS ADBE CRM INTU ADSK NOW WDAY FTNT PTC TYL TRMB FICO GEN PANW",
    "HARD": "AAPL HPQ NTAP STX WDC SMCI CSCO CIEN FFIV MSI APH GLW COHR TEL JBL FLEX ZBRA TDY ROP IBM",
    "UTIL": "NEE DUK SO AEP D EXC XEL SRE PCG ED PEG WEC ES DTE ETR AEE CMS NRG AES AWK",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--src", default=str(ROOT / "data" / "sp500_yahoo"))
    parser.add_argument("--out", default=str(ROOT / "data" / "find3" / "SP500"))
    parser.add_argument("--train", default="2021-01-01:2023-12-31")
    parser.add_argument("--valid", default="2024-01-01:2024-12-31")
    parser.add_argument("--test", default="2025-01-01:2025-12-31")
    parser.add_argument("--min-coverage", type=float, default=0.98)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--industry", choices=["GICS Sub-Industry", "GICS Sector"],
                        default="GICS Sub-Industry")
    parser.add_argument("--market", default=MARKET, help="market name used in file names")
    parser.add_argument("--tickers", default="", help="space- or comma-separated subset of members")
    parser.add_argument("--sectors", action="store_true",
                        help="build every SECTORS universe into data/find3/<name> (k defaults to 5)")
    args = parser.parse_args()
    if args.sectors:
        for name, tickers in SECTORS.items():
            build(argparse.Namespace(**{**vars(args), "market": name, "tickers": tickers,
                                        "out": str(ROOT / "data" / "find3" / name),
                                        "k": 5 if args.k == 10 else args.k}))
    else:
        build(args)


def build(args):
    market = args.market
    src, sup = Path(args.src), Path(args.out) / "stock_sup"
    (sup / "2013-01-01").mkdir(parents=True, exist_ok=True)
    (sup / "relation" / "all").mkdir(parents=True, exist_ok=True)
    train, valid, test = (getattr(args, p).split(":") for p in ("train", "valid", "test"))

    frames = {}
    members = (src / "members.txt").read_text().split()
    if args.tickers:
        wanted = args.tickers.replace(",", " ").split()
        missing = sorted(set(wanted) - set(members))
        if missing:
            raise SystemExit(f"not S&P 500 members in {src}: {' '.join(missing)}")
        members = wanted
    for ticker in members:
        raw = pd.read_csv(src / "csv" / f"{ticker}.csv", parse_dates=["date"], index_col="date")
        close = raw["close"]
        feats = pd.concat([close.rolling(w).mean() for w in (5, 10, 20, 30)] + [close], axis=1)
        feats.columns = FEATURES
        frames[ticker] = feats.loc[train[0]:test[1]]
    days = sorted(set().union(*(f.index for f in frames.values())))
    days = pd.DatetimeIndex(days)
    coverage = {t: f.reindex(days)["Close"].notna().mean() for t, f in frames.items()}
    tickers = sorted(t for t, c in coverage.items() if c >= args.min_coverage)
    dropped = sorted(set(frames) - set(tickers))

    in_train = days <= pd.Timestamp(train[1])
    panel = []
    for ticker in tickers:
        feats = frames[ticker].reindex(days)
        feats = feats / feats["Close"][in_train].max()
        panel.append(feats.loc[in_train, "Close"].ffill().bfill().to_numpy())
        out = feats.fillna(-1234.0)
        out.insert(0, "date", days.strftime("%Y-%m-%d"))
        out.to_csv(sup / "2013-01-01" / f"{market}_{ticker}_1.csv", index=False, float_format="%.6f")
    (sup / f"{market}_tickers_qualify_dr-0.98_min-5_smooth.csv").write_text("\n".join(tickers) + "\n")
    split = dict(trade_dates=len(days),
                 valid_index=int((days < pd.Timestamp(valid[0])).sum()),
                 test_index=int((days < pd.Timestamp(test[0])).sum()))
    (sup / f"{market}_split.json").write_text(json.dumps(split))

    blocks, counts = [nearest_hyperedges(np.stack(panel), args.k)], {}
    counts["nearest_close"] = blocks[0].shape[1]
    gics = pd.read_csv(src / "gics.csv").set_index("Symbol")[args.industry].reindex(tickers)
    for _, members in gics.groupby(gics).groups.items():
        if len(members) >= 2:
            col = np.zeros(len(tickers), dtype=np.float32)
            col[[tickers.index(t) for t in members]] = 1
            blocks.append(col[:, None])
    counts["industry"] = len(blocks) - 1
    incidence = np.concatenate(blocks, axis=1)
    path = sup / "relation" / "all" / f"{market}_all_relation_train_mix.npy"
    np.save(path, incidence)

    meta = dict(market=market, stocks=len(tickers), dropped=dropped, days=len(days),
                first_day=str(days[0].date()), last_day=str(days[-1].date()), split=split,
                train=train, valid=valid, test=test, hyperedges=int(incidence.shape[1]),
                by_type=counts, industry=args.industry, k=args.k,
                stocks_without_industry=int(gics.isna().sum()))
    (Path(args.out) / "meta.json").write_text(json.dumps(meta, indent=1))
    print(market, json.dumps({k: v for k, v in meta.items() if k != "dropped"}))
    print(f"dropped {len(dropped)} stocks with < {args.min_coverage:.0%} of days: {' '.join(dropped)}")


if __name__ == "__main__":
    main()
