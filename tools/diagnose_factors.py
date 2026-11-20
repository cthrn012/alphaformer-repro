#!/usr/bin/env python3
"""How much IC can a universe measure? Noise floor plus textbook factors.

    .venv/bin/python tools/diagnose_factors.py --data-dir ~/.qlib/qlib_data/us_sp500_1d \
        --index sp500 --train 2012-01-01:2021-12-31 --test 2022-01-01:2026-10-16

For each horizon it prints train and test IC for a few well-known factors, and the
range random-noise factors reach on the test period. A trained pool whose test IC
sits inside that range is indistinguishable from noise.
"""
import argparse
import logging
import warnings

import numpy as np
import pandas as pd


def ic_by_day(factor, future_return, method):
    if method == "rank":
        factor, future_return = factor.rank(axis=1), future_return.rank(axis=1)
    return factor.corrwith(future_return, axis=1).dropna()


def main():
    warnings.filterwarnings("ignore")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--index", required=True)
    parser.add_argument("--train", required=True, help="start:end")
    parser.add_argument("--test", required=True, help="start:end")
    parser.add_argument("--horizons", default="1,5,20")
    parser.add_argument("--random-draws", type=int, default=100)
    args = parser.parse_args()

    import qlib
    from qlib.config import REG_CN
    from qlib.data import D
    qlib.init(provider_uri=args.data_dir, region=REG_CN, logging_level=logging.ERROR,
              kernels=1)
    train = slice(*args.train.split(":"))
    test = slice(*args.test.split(":"))
    close = D.features(D.instruments(args.index), ["$close"])["$close"].unstack(0)
    returns = close.pct_change()
    factors = {
        "momentum_20d": close / close.shift(20) - 1,
        "momentum_60d": close / close.shift(60) - 1,
        "reversal_5d": -(close / close.shift(5) - 1),
        "low_vol_20d": -returns.rolling(20).std(),
        "price_level": np.log(close),
    }
    print(f"{close.shape[1]} stocks; median {close.loc[test].notna().sum(axis=1).median():.0f} "
          f"per test day")
    rng = np.random.default_rng(0)
    for horizon in (int(h) for h in args.horizons.split(",")):
        future = close.shift(-horizon) / close - 1
        print(f"\n== horizon {horizon}: IC% (t, non-overlapping days) | Rank IC%")
        for name, factor in factors.items():
            cells = []
            for period in (train, test):
                ic = ic_by_day(factor.loc[period], future.loc[period], "pearson")
                rank_ic = ic_by_day(factor.loc[period], future.loc[period], "rank")
                sample = ic.iloc[::horizon]  # overlapping windows overstate t
                t = sample.mean() / (sample.std() / np.sqrt(len(sample)))
                cells.append(f"{100 * ic.mean():+6.2f} (t={t:+5.1f}) | {100 * rank_ic.mean():+6.2f}")
            print(f"  {name:14s} train {cells[0]}   test {cells[1]}")
        noise = []
        for _ in range(args.random_draws):
            random = pd.DataFrame(rng.standard_normal(close.shape), index=close.index,
                                  columns=close.columns)
            noise.append(ic_by_day(random.loc[test], future.loc[test], "pearson").mean())
        print(f"  random factors on test: 95% within ±{100 * np.percentile(np.abs(noise), 95):.2f}%")


if __name__ == "__main__":
    main()
