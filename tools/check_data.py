#!/usr/bin/env python3
"""Check that Qlib returns real values before spending time on training.

    python tools/check_data.py --start 2021-01-01 --end 2021-12-31

Loads close and its 20-day mean for one index, prints a sample and exits non-zero
if the values look wrong.
"""
import argparse
import sys

import qlib
from qlib.config import REG_CN
from qlib.data import D


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", default="~/.qlib/qlib_data/cn_data_baostock_index")
    parser.add_argument("--index", default="csi300")
    parser.add_argument("--start", required=True)
    parser.add_argument("--end", required=True)
    args = parser.parse_args()

    qlib.init(provider_uri=args.data_dir, region=REG_CN)
    calendar = D.calendar(start_time=args.start, end_time=args.end)
    frame = D.features(D.instruments(args.index), ["$close", "Mean($close, 20)"],
                       start_time=args.start, end_time=args.end)
    frame.columns = ["close", "mean20"]
    per_day = frame["close"].notna().groupby(level="datetime").sum()

    print(f"calendar days: {len(calendar)} ({calendar[0].date()}..{calendar[-1].date()})")
    print(f"rows: {len(frame)}, stocks: {frame.index.get_level_values(0).nunique()}")
    print(f"non-null close per day: min {per_day.min()}, median {per_day.median():.0f}, "
          f"max {per_day.max()}")
    print(f"null share: close {frame['close'].isna().mean():.4f}, "
          f"mean20 {frame['mean20'].isna().mean():.4f}")
    print(frame.describe().loc[["min", "50%", "max"]].to_string())
    print(frame.dropna().groupby(level=0).tail(1).head(5).to_string())

    problems = []
    if frame.empty:
        problems.append("no rows returned")
    elif (frame["close"].dropna() <= 0).any():
        problems.append("non-positive close prices")
    elif per_day.median() < 250:
        problems.append("fewer than 250 stocks on a typical day")
    for problem in problems:
        print(f"PROBLEM: {problem}")
    print("FAILED" if problems else "OK")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
