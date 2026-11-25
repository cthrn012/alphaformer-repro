#!/usr/bin/env python3
"""ML baselines from the paper (LightGBM, XGBoost, MLP) on the same data and target.

    .venv/bin/python tools/ml_baselines.py --models lgbm,xgb,mlp --seeds 0,1,2

Features are Qlib's Alpha158. The label is the --horizon-day return (default 20, as
for AlphaGen), Ref($close, -h) / $close - 1. Hyperparameters follow the paper's Table 11.
Validation data is used only for early stopping. Test IC and Rank IC are the
daily cross-sectional correlations averaged over test days, as in AlphaGen.

Writes results/baselines_<name>.csv and prints one row per model and seed.
"""
import argparse
import glob
import logging
import os
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def ensure_libomp():
    """LightGBM/XGBoost wheels need libomp; reuse scikit-learn's copy (no Homebrew)."""
    if os.environ.get("_ML_BASELINES_LIBOMP"):
        return
    import sklearn
    dylibs = os.path.join(os.path.dirname(sklearn.__file__), ".dylibs")
    if glob.glob(os.path.join(dylibs, "libomp.dylib")):
        env = dict(os.environ, _ML_BASELINES_LIBOMP="1",
                   DYLD_LIBRARY_PATH=os.pathsep.join(
                       p for p in (dylibs, os.environ.get("DYLD_LIBRARY_PATH")) if p))
        os.execve(sys.executable, [sys.executable, *sys.argv], env)


def daily_ic(pred, label):
    frame = pd.DataFrame({"pred": pred, "label": label}).dropna()
    by_day = frame.groupby(level="datetime")
    ic = by_day.apply(lambda d: d["pred"].corr(d["label"]))
    rank_ic = by_day.apply(lambda d: d["pred"].corr(d["label"], method="spearman"))
    return ic.mean(), rank_ic.mean(), ic.std()


EARLY_STOP = True  # set by --no-early-stopping


def fit_lgbm(seed, train, valid):
    import lightgbm as lgb
    model = lgb.LGBMRegressor(
        num_leaves=210, max_depth=8, learning_rate=0.05, colsample_bytree=0.9,
        subsample=0.8, subsample_freq=5, n_estimators=1000, random_state=seed,
        n_jobs=8, verbose=-1)
    if not EARLY_STOP:
        model.fit(*train)
        return model.predict, model.n_estimators
    model.fit(*train, eval_set=[valid],
              callbacks=[lgb.early_stopping(50, verbose=False)])
    return model.predict, model.best_iteration_


def fit_xgb(seed, train, valid):
    import xgboost as xgb
    model = xgb.XGBRegressor(
        colsample_bytree=0.9, max_depth=8, learning_rate=0.05, subsample=0.9,
        n_estimators=1000, early_stopping_rounds=50 if EARLY_STOP else None,
        random_state=seed, n_jobs=8, tree_method="hist")
    model.fit(*train, eval_set=[valid], verbose=False)
    return model.predict, model.best_iteration if EARLY_STOP else model.n_estimators


def fit_mlp(seed, train, valid, epochs=100, patience=10):
    import torch
    from torch import nn
    torch.manual_seed(seed)
    x, y = (torch.tensor(a, dtype=torch.float32) for a in train)
    xv, yv = (torch.tensor(a, dtype=torch.float32) for a in valid)
    model = nn.Sequential(nn.Linear(x.shape[1], 64), nn.ReLU(),
                          nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1))
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    best, best_state, waited, epoch = float("inf"), None, 0, 0
    for epoch in range(epochs):
        model.train()
        for idx in torch.randperm(len(x)).split(512):
            optimizer.zero_grad()
            nn.functional.mse_loss(model(x[idx]).squeeze(1), y[idx]).backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            loss = nn.functional.mse_loss(model(xv).squeeze(1), yv).item()
        if loss < best:
            best, waited = loss, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            waited += 1
            if waited >= patience:
                break
    model.load_state_dict(best_state)

    def predict(features):
        with torch.no_grad():
            return model(torch.tensor(features, dtype=torch.float32)).squeeze(1).numpy()
    return predict, epoch


MODELS = {"lgbm": fit_lgbm, "xgb": fit_xgb, "mlp": fit_mlp}


def load(args):
    import qlib
    from qlib.config import REG_CN
    from qlib.contrib.data.handler import Alpha158
    qlib.init(provider_uri=args.data_dir, region=REG_CN, logging_level=logging.ERROR,
              kernels=args.kernels)
    # Normalize features with train statistics only, then fill gaps with 0.
    handler = Alpha158(
        instruments=args.index, start_time=args.train[0], end_time=args.test[1],
        fit_start_time=args.train[0], fit_end_time=args.train[1],
        infer_processors=[
            {"class": "RobustZScoreNorm", "kwargs": {"fields_group": "feature",
                                                    "clip_outlier": True}},
            {"class": "Fillna", "kwargs": {"fields_group": "feature"}}],
        learn_processors=[{"class": "DropnaLabel"},
                          {"class": "CSZScoreNorm", "kwargs": {"fields_group": "label"}}],
        label=([f"Ref($close, -{args.horizon}) / $close - 1"], ["LABEL0"]))
    learn = handler.fetch(col_set=["feature", "label"], data_key="learn")   # z-scored label, for fitting
    infer = handler.fetch(col_set=["feature", "label"], data_key="infer")   # raw label, for scoring
    pick = lambda frame, period: frame.loc[pd.IndexSlice[period[0]:period[1], :], :]
    return {name: pick(learn if name != "test" else infer, getattr(args, name))
            for name in ("train", "valid", "test")}


def main():
    warnings.filterwarnings("ignore")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", default="~/.qlib/qlib_data/us_sp500_1d")
    parser.add_argument("--index", default="sp500")
    parser.add_argument("--train", default="2012-01-01:2019-12-31")
    parser.add_argument("--valid", default="2020-01-01:2021-12-31")
    parser.add_argument("--test", default="2022-01-01:2026-09-30")
    parser.add_argument("--models", default="lgbm,xgb,mlp")
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--kernels", type=int, default=4)
    parser.add_argument("--name", default="sp500")
    parser.add_argument("--horizon", type=int, default=20,
                        help="label: return over the next N days (1 for the DCSA setup)")
    parser.add_argument("--dcsa", action="store_true",
                        help="also report ICIR, RankICIR and the TopkDropout backtest "
                             "(tools/dcsa_eval.py); needs --horizon 1")
    parser.add_argument("--no-early-stopping", action="store_true",
                        help="train all 1000 rounds (Table 11 lists 1000 for XGBoost)")
    args = parser.parse_args()
    global EARLY_STOP
    EARLY_STOP = not args.no_early_stopping
    for period in ("train", "valid", "test"):
        setattr(args, period, getattr(args, period).split(":"))

    started = time.time()
    data = load(args)
    print(f"features loaded in {time.time() - started:.0f}s: " + ", ".join(
        f"{k} {v.shape[0]} rows" for k, v in data.items()), flush=True)
    xy = {k: (v["feature"].values, v["label"].values[:, 0]) for k, v in data.items()}
    test_label = data["test"]["label"].iloc[:, 0]
    if args.dcsa:
        if args.horizon != 1:
            raise SystemExit("--dcsa scores next-day returns; use --horizon 1")
        import dcsa_eval
        close = dcsa_eval.load_returns(args.index, args.test[0], args.test[1])

    rows = []
    for model in args.models.split(","):
        for seed in (int(s) for s in args.seeds.split(",")):
            t0 = time.time()
            predict, iterations = MODELS[model](seed, xy["train"], xy["valid"])
            pred = pd.Series(predict(xy["test"][0]), index=test_label.index)
            ic, rank_ic, ic_std = daily_ic(pred, test_label)
            row = dict(model=model, seed=seed, test_ic=ic, test_rank_ic=rank_ic,
                       ic_std=ic_std, iterations=iterations,
                       seconds=round(time.time() - t0, 1))
            if args.dcsa:
                row.update(dcsa_eval.evaluate(pred, close))
                print("    " + dcsa_eval.describe(row), flush=True)
            rows.append(row)
            print(f"{model} seed {seed}: IC {100 * ic:.2f}%  Rank IC {100 * rank_ic:.2f}%  "
                  f"({iterations} iters, {time.time() - t0:.0f}s)", flush=True)
    out = ROOT / "results" / f"baselines_{args.name}.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    cols = ["test_ic", "test_rank_ic"] + (dcsa_eval.SUMMARY if args.dcsa else [])
    summary = pd.DataFrame(rows).groupby("model")[cols].agg(["mean", "std"])
    print(summary.round(4).to_string())
    print(f"wrote {out}")


if __name__ == "__main__":
    ensure_libomp()
    import pandas as pd  # noqa: E402  (after the re-exec)
    main()
