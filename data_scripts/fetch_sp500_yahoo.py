#!/usr/bin/env python3
"""Download daily prices for today's S&P 500 members from Yahoo Finance as CSVs.

Runs in its own environment, because yfinance needs a newer Python than the
training env (3.8):

    uv run --no-project --python 3.12 --with yfinance==1.8.0 --with lxml \
        --with html5lib data_scripts/fetch_sp500_yahoo.py --start 2011-01-01

Then convert with data_scripts/dump_qlib.py (training env).

Caveats, also in docs/REPRO_LOG.md:
- Survivorship bias: only current members. Companies that left the index (often
  after doing badly) are not included, and Yahoo has no data for most of them.
- Prices are split- and dividend-adjusted (auto_adjust=True).
- Yahoo has no VWAP, so vwap = (high + low + close) / 3, the "typical price".
"""
import argparse
import io
import sys
import time
import urllib.request
from pathlib import Path

import pandas as pd
import yfinance as yf

ROOT = Path(__file__).resolve().parent.parent
WIKI = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
BATCH = 50  # tickers per request; small batches and a pause keep Yahoo happy
PAUSE = 5


def current_members():
    request = urllib.request.Request(WIKI, headers={"User-Agent": "Mozilla/5.0"})
    html = urllib.request.urlopen(request, timeout=30).read().decode()
    table = pd.read_html(io.StringIO(html), attrs={"id": "constituents"})[0]
    # Yahoo writes BRK.B as BRK-B
    return sorted(table["Symbol"].str.replace(".", "-", regex=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--start", default="2011-01-01")
    parser.add_argument("--end", default=None, help="exclusive; default today")
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "sp500_yahoo")
    args = parser.parse_args()
    csv_dir = args.out / "csv"
    csv_dir.mkdir(parents=True, exist_ok=True)

    tickers = current_members()
    (args.out / "members.txt").write_text("\n".join(tickers) + "\n")
    todo = [t for t in tickers if not (csv_dir / f"{t}.csv").exists()]
    print(f"{len(tickers)} members, {len(todo)} to download", flush=True)

    missing = []
    for i in range(0, len(todo), BATCH):
        batch = todo[i:i + BATCH]
        frame = yf.download(batch, start=args.start, end=args.end, auto_adjust=True,
                            group_by="ticker", progress=False, threads=4)
        for ticker in batch:
            try:
                df = frame[ticker].dropna(how="all")
            except KeyError:
                df = pd.DataFrame()
            if df.empty:
                missing.append(ticker)
                continue
            df = df.rename(columns=str.lower)[["open", "high", "low", "close", "volume"]]
            df["vwap"] = (df["high"] + df["low"] + df["close"]) / 3
            df["factor"] = 1.0  # prices are already adjusted
            df.index.name = "date"
            df["symbol"] = ticker
            df.to_csv(csv_dir / f"{ticker}.csv")
        print(f"{min(i + BATCH, len(todo))}/{len(todo)} done, {len(missing)} missing",
              flush=True)
        time.sleep(PAUSE)
    print(f"missing: {missing}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
