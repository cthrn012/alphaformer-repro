#!/usr/bin/env python3
"""Score S&P 500 AlphaGen runs with the DCSA protocol and compare with the baselines.

    PYTHONPATH=third_party/alphagen .venv/bin/python tools/score_sp500.py --name sp500_dcsa_h1

For every finished run of the config (an "ok" manifest and a summary.json) it rebuilds
the final pool's ensemble signal on the test period and scores it with
tools/dcsa_eval.py (IC, ICIR, RankIC, RankICIR, TopkDropout AR / Sharpe / MDD).
If results/baselines_<name>.csv exists (tools/ml_baselines.py --dcsa), it adds those
rows and Welch t-tests of AlphaGen against each baseline across seeds.

Writes results/<name>_dcsa_scored.csv and results/<name>_dcsa_table.csv.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import dcsa_eval  # noqa: E402


def finished_runs(name):
    pattern = re.compile(rf"\d{{8}}T\d{{6}}_{re.escape(name)}_s\d+")
    for run in sorted(p for p in (ROOT / "runs").iterdir() if pattern.fullmatch(p.name)):
        manifest = ROOT / "results" / "manifests" / f"{run.name}.json"
        status = json.loads(manifest.read_text()).get("status") if manifest.exists() else None
        if status != "ok" or not (run / "summary.json").exists():
            print(f"skipped {run.name}: status {status}", flush=True)
            continue
        yield run, json.loads((run / "summary.json").read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--name", default="sp500_dcsa_h1")
    args = parser.parse_args()
    config = json.loads((ROOT / "experiments" / "configs" / f"{args.name}.json").read_text())
    cfg = config["args"]
    if int(cfg.get("horizon", 20)) != 1:
        raise SystemExit("the DCSA protocol scores next-day returns; this config is not horizon 1")

    import torch
    from alphagen.data.expression import Feature, FeatureType, Ref
    from alphagen.data.parser import parse_expression
    from alphagen_qlib.calculator import QLibStockDataCalculator
    from alphagen_qlib.stock_data import StockData, initialize_qlib

    initialize_qlib(str(Path(cfg["data_dir"]).expanduser()))
    data = StockData(instrument=cfg["instruments"], start_time=cfg["test_start"],
                     end_time=cfg["test_end"], device=torch.device("cpu"))
    close = Feature(FeatureType.CLOSE)
    calc = QLibStockDataCalculator(data, Ref(close, -1) / close - 1)
    dates = data._dates[data.max_backtrack_days:len(data._dates) - data.max_future_days]
    ret = dcsa_eval.load_returns(cfg["instruments"], cfg["test_start"], cfg["test_end"])

    rows = []
    for run, summary in finished_runs(args.name):
        exprs = [parse_expression(f["expr"]) for f in summary["formulas"]]
        weights = [f["weight"] for f in summary["formulas"]]
        alpha = calc.make_ensemble_alpha(exprs, weights).numpy()
        signal = pd.DataFrame(alpha, index=pd.DatetimeIndex(dates), columns=list(data.stock_ids))
        row = dict(model="alphagen", seed=summary["seed"], **dcsa_eval.evaluate(signal, ret))
        print(f"alphagen seed {row['seed']}: " + dcsa_eval.describe(row), flush=True)
        rows.append(row)
    table = pd.DataFrame(rows)
    table.to_csv(ROOT / "results" / f"{args.name}_dcsa_scored.csv", index=False)

    baselines = ROOT / "results" / f"baselines_{args.name}.csv"
    if baselines.exists():
        table = pd.concat([table, pd.read_csv(baselines)], ignore_index=True)
    cols = [c for c in dcsa_eval.SUMMARY if c in table]
    summary = table.groupby("model")[cols].agg(["mean", "std"])
    if "alphagen" in summary.index and len(rows) > 1:
        from scipy.stats import ttest_ind
        ours = table[table.model == "alphagen"]
        for other in summary.index.drop("alphagen"):
            theirs = table[table.model == other]
            p = {c: ttest_ind(ours[c], theirs[c], equal_var=False).pvalue for c in ("ic", "rank_ic", "sr")}
            print(f"alphagen vs {other}: Welch p  IC {p['ic']:.3g}  RankIC {p['rank_ic']:.3g}  "
                  f"SR {p['sr']:.3g}")
    summary.to_csv(ROOT / "results" / f"{args.name}_dcsa_table.csv")
    pd.set_option("display.width", 250)
    print(summary.round(4).to_string())


if __name__ == "__main__":
    main()
