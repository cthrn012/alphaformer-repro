#!/usr/bin/env python3
"""Build FinD3's input folder for our S&P 500 data (FinD3's protocol, our stocks).

    .venv/bin/python tools/find3_prep_sp500.py            # train 2021-23, valid 2024, test 2025
    .venv/bin/python tools/find3_prep_sp500.py --sectors  # the 4 sector universes (SECTORS below)
    .venv/bin/python tools/find3_prep_sp500.py --sectors --source crsp   # point-in-time universes
        (data/crsp from tools/wrds_sectors.py; written to data/find3/<SECTOR>_crsp)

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
- --source crsp: stocks and GICS codes as of --asof from tools/wrds_sectors.py (CRSP total-return
  index instead of Yahoo closes). Every stock is kept, including those delisted later: after
  its last day it is missing (-1234), which FinD3 and the scorer mask, so there is no
  survivorship bias and no coverage filter.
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
    parser.add_argument("--source", choices=["yahoo", "crsp"], default="yahoo",
                        help="yahoo: today's members (SECTORS); crsp: members as of --asof from "
                             "tools/wrds_sectors.py, delisted stocks included (needs --sectors)")
    parser.add_argument("--asof", default="2020-12-31", help="--source crsp: universe date")
    parser.add_argument("--crsp", default=str(ROOT / "data" / "crsp"), help="tools/wrds_sectors.py output")
    args = parser.parse_args()
    if args.source == "crsp" and not args.sectors:
        parser.error("--source crsp builds the sector universes; add --sectors")
    if args.sectors:
        crsp = crsp_sectors(args) if args.source == "crsp" else None
        for name, tickers in SECTORS.items():
            sub = dict(market=name, tickers=tickers, out=str(ROOT / "data" / "find3" / name),
                       k=5 if args.k == 10 else args.k)
            if crsp:
                sub.update(out=sub["out"] + "_crsp", tickers=" ".join(crsp[name][0]))
            build(argparse.Namespace(**{**vars(args), **sub}), crsp[name] if crsp else None)
    else:
        build(args)


def crsp_sectors(args):
    """Per sector: (tickers, closes, industry) from tools/wrds_sectors.py. The close is a
    total-return index (dividends included, like Yahoo's adjusted close), NaN after delisting."""
    tag = args.asof.replace("-", "")
    members = pd.read_csv(Path(args.crsp) / f"members_{tag}.csv", dtype={"gsubind": str, "ticker": str})
    ret = pd.read_parquet(Path(args.crsp) / f"returns_{tag}.parquet")
    out = {}
    for name in SECTORS:
        part = members[members["sector"] == name]
        if part.empty:
            raise SystemExit(f"no {name} stocks in members_{tag}.csv")
        closes = {}
        for t in part["ticker"]:
            r = ret[t].loc[ret[t].first_valid_index():ret[t].last_valid_index()]
            closes[t] = (1 + r.fillna(0)).cumprod()   # a missing day inside the series: no change
        industry = dict(zip(part["ticker"], part["gsubind"]))
        out[name] = (list(part["ticker"]), closes, industry)
    return out


def build(args, crsp=None):
    """crsp: (tickers, closes, industry) from crsp_sectors, else Yahoo files under --src."""
    market = args.market
    src, sup = Path(args.src), Path(args.out) / "stock_sup"
    (sup / "2013-01-01").mkdir(parents=True, exist_ok=True)
    (sup / "relation" / "all").mkdir(parents=True, exist_ok=True)
    train, valid, test = (getattr(args, p).split(":") for p in ("train", "valid", "test"))

    frames = {}
    members = crsp[0] if crsp else (src / "members.txt").read_text().split()
    if args.tickers and not crsp:
        wanted = args.tickers.replace(",", " ").split()
        missing = sorted(set(wanted) - set(members))
        if missing:
            raise SystemExit(f"not S&P 500 members in {src}: {' '.join(missing)}")
        members = wanted
    for ticker in members:
        if crsp:
            close = crsp[1][ticker]
        else:
            close = pd.read_csv(src / "csv" / f"{ticker}.csv", parse_dates=["date"], index_col="date")["close"]
        feats = pd.concat([close.rolling(w).mean() for w in (5, 10, 20, 30)] + [close], axis=1)
        feats.columns = FEATURES
        frames[ticker] = feats.loc[train[0]:test[1]]
    days = sorted(set().union(*(f.index for f in frames.values())))
    days = pd.DatetimeIndex(days)
    coverage = {t: f.reindex(days)["Close"].notna().mean() for t, f in frames.items()}
    # crsp: keep every stock (a later delisting is not known on the universe date)
    tickers = sorted(t for t, c in coverage.items() if crsp or c >= args.min_coverage)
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
    if crsp:   # GICS sub-industry as of the universe date
        gics = pd.Series(crsp[2]).reindex(tickers)
    else:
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
                stocks_without_industry=int(gics.isna().sum()), source=args.source,
                asof=args.asof if crsp else None,
                coverage={t: round(float(coverage[t]), 3) for t in tickers})
    (Path(args.out) / "meta.json").write_text(json.dumps(meta, indent=1))
    print(market, json.dumps({k: v for k, v in meta.items() if k != "dropped"}))
    print(f"dropped {len(dropped)} stocks with < {args.min_coverage:.0%} of days: {' '.join(dropped)}")


if __name__ == "__main__":
    main()
