#!/usr/bin/env python3
"""LightGBM on the semis intraday bars, scored exactly like the AlphaGen runs.

    PYTHONPATH=third_party/alphagen .venv/bin/python tools/lgbm_semis.py --bars 5min --horizon 1
    PYTHONPATH=third_party/alphagen .venv/bin/python tools/lgbm_semis.py --bars 5min --horizon 12

Same data, periods and target as tools/rl_semis.py:
- Features: Qlib's Alpha158 computed on the bars (its windows of 5-60 are bars here).
  Normalized with training-period statistics only.
- Label: the `horizon`-bar return Ref($close, -h) / $close - 1, z-scored per bar for
  fitting. Train and test bars come from rl_semis.plan_segments, so LightGBM trains on
  exactly the bars AlphaGen trained on (no validation set; Table 11 settings, 1000
  rounds, as in ml_baselines.py).
- Scoring: tools/score_semis.score (no overnight target, long top 3 / short bottom 3,
  costs in bp per unit of turnover), plus the reversal baselines.

Writes results/<bars>_h<h>_lgbm_scored.csv.
"""
import argparse
import logging
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import ml_baselines  # noqa: E402
from ml_baselines import ensure_libomp, fit_lgbm  # noqa: E402

ml_baselines.EARLY_STOP = False  # no validation set: train all 1000 rounds


def features(qlib_dir, instruments, start, end, fit_end, horizon, kernels):
    import qlib
    from qlib.config import REG_CN
    from qlib.contrib.data.handler import Alpha158
    qlib.init(provider_uri=str(Path(qlib_dir).expanduser()), region=REG_CN,
              logging_level=logging.ERROR, kernels=kernels)
    handler = Alpha158(
        instruments=instruments, start_time=start, end_time=end,
        fit_start_time=start, fit_end_time=fit_end,
        infer_processors=[
            {"class": "RobustZScoreNorm", "kwargs": {"fields_group": "feature",
                                                    "clip_outlier": True}},
            {"class": "Fillna", "kwargs": {"fields_group": "feature"}}],
        learn_processors=[{"class": "DropnaLabel"},
                          {"class": "CSZScoreNorm", "kwargs": {"fields_group": "label"}}],
        label=([f"Ref($close, -{horizon}) / $close - 1"], ["LABEL0"]))
    learn = handler.fetch(col_set=["feature", "label"], data_key="learn")
    infer = handler.fetch(col_set=["feature"], data_key="infer")
    return learn, infer


def main():
    warnings.filterwarnings("ignore")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--bars", default="5min")
    parser.add_argument("--qlib-dir", default=None)
    parser.add_argument("--instruments", default="semis")
    parser.add_argument("--semis-research", default="~/Documents/semis-research")
    parser.add_argument("--test-start", default="2026-01-01")
    parser.add_argument("--backtrack", type=int, default=100)
    parser.add_argument("--horizon", type=int, default=1)
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--costs", default="0,0.5,1,2", help="bps per unit turnover")
    parser.add_argument("--kernels", type=int, default=4)
    parser.add_argument("--valid-start", default=None,
                        help="real date; train before it, early-stop on it..train end")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    qlib_dir = args.qlib_dir or f"~/.qlib/qlib_data/us_semis_{args.bars}"
    costs = [float(c) for c in args.costs.split(",")]
    h = args.horizon

    sys.path.insert(0, str(Path(args.semis_research).expanduser()))
    import baseline_reversal as br
    import pandas as pd
    from rl_semis import plan_segments
    from score_semis import full_close, score, to_real_index

    train_start, train_end, test_start, test_end = plan_segments(
        qlib_dir, args.test_start, args.backtrack, h)
    t0 = time.time()
    learn, infer = features(qlib_dir, args.instruments, train_start, test_end,
                            train_end, h, args.kernels)
    dates = lambda frame: frame.index.get_level_values("datetime")
    train = learn[(dates(learn) >= pd.Timestamp(train_start)) & (dates(learn) <= pd.Timestamp(train_end))]
    test = infer[(dates(infer) >= pd.Timestamp(test_start)) & (dates(infer) <= pd.Timestamp(test_end))]
    print(f"features in {time.time() - t0:.0f}s: train {len(train)} rows, test {len(test)} rows, "
          f"{train['feature'].shape[1]} features", flush=True)
    valid = None
    if args.valid_start:
        # Hold out the end of the training period (real time) for early stopping.
        real = to_real_index(dates(train), qlib_dir)
        late = real >= pd.Timestamp(args.valid_start)
        valid = (train[late]["feature"].values, train[late]["label"].values[:, 0])
        train = train[~late]
        ml_baselines.EARLY_STOP = True
        print(f"early stopping on bars from {args.valid_start}: {late.sum()} rows", flush=True)
    x_train, y_train = train["feature"].values, train["label"].values[:, 0]

    px = full_close(qlib_dir, args.instruments)
    rows = [dict(name="reversal_1bar", seed="", **score(-(px / px.shift(1) - 1), px, br,
                                                         costs, args.test_start, h))]
    if h > 1:
        rows.append(dict(name=f"reversal_{h}bar", seed="", **score(
            -(px / px.shift(h) - 1), px, br, costs, args.test_start, h)))
    for seed in (int(s) for s in args.seeds.split(",")):
        t1 = time.time()
        predict, iterations = fit_lgbm(seed, (x_train, y_train), valid)
        pred = pd.Series(predict(test["feature"].values), index=test.index)
        signal = pred.unstack("instrument")
        signal.index = to_real_index(signal.index, qlib_dir)
        signal.columns = [c.upper() for c in signal.columns]
        row = score(signal, px, br, costs, args.test_start, h)
        rows.append(dict(name="lightgbm", seed=seed, **row))
        print(f"lightgbm seed {seed}: Rank IC {100 * row['rank_ic']:.2f}% (t {row['t']:.1f}), "
              f"gross Sharpe {row['sharpe_gross']:.2f}, breakeven {row['breakeven_bp']:.2f} bp "
              f"({iterations} rounds, {time.time() - t1:.0f}s)", flush=True)

    table = pd.DataFrame(rows)
    tag = "_es" if args.valid_start else ""
    out = Path(args.out) if args.out else ROOT / "results" / f"semis_{args.bars}_h{h}_lgbm{tag}_scored.csv"
    table.to_csv(out, index=False)
    shown = table.copy()
    for col in ("rank_ic", "rank_ic_incl_overnight"):
        shown[col] = 100 * shown[col]
    pd.set_option("display.width", 250)
    print(shown.round(3).to_string(index=False))
    print(f"wrote {out}")


if __name__ == "__main__":
    ensure_libomp()
    main()
