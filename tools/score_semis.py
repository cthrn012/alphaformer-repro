#!/usr/bin/env python3
"""Score trained semis AlphaGen pools the way semis-research scores its baselines.

    PYTHONPATH=third_party/alphagen .venv/bin/python tools/score_semis.py --bars 5min

For every finished run of the given bar size (an out/done.json from rl_semis.py, or
an "ok" manifest from run_experiment.py, and a pool saved at the full step count; any
other run is listed as skipped) it loads the final pool (formulas and weights),
computes the ensemble signal on the test bars, and scores it with the functions in
~/Documents/semis-research/baseline_reversal.py:

- Rank IC against the next bar's return, with no target on the last bar of each day
  (no overnight holding), as the baselines do. "Rank IC incl. overnight" keeps that
  bar, which is what AlphaGen itself reported during training.
- A long-short portfolio (top 3 / bottom 3 of 10 stocks each bar), Sharpe before and
  after costs, at several cost levels (basis points per unit of turnover).

The 1-bar reversal baseline is scored the same way on the same bars, as a check
against semis-research/results/baseline_reversal.csv.
Prices come from the Qlib folder, which convert_to_qlib.py built from the same
parquet bars the baselines read.
"""
import argparse
import glob
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))


class Unfinished(Exception):
    """A run that can't be scored yet; the message says why."""


def pool_steps(path):
    return int(re.search(r"(\d+)_steps_pool", path).group(1))


def wanted_steps(run):
    """Configured steps if the run is recorded as finished, else raise Unfinished.

    rl_semis.py writes out/done.json when training ends. Older runs only have the
    manifest run_experiment.py writes to results/manifests/<run_id>.json on exit.
    """
    done = run / "out" / "done.json"
    if done.exists():
        return int(json.loads(done.read_text())["steps"])
    manifest = ROOT / "results" / "manifests" / f"{run.name}.json"
    if not manifest.exists():
        raise Unfinished("no done.json or manifest (still training or stopped)")
    record = json.loads(manifest.read_text())
    if record.get("status") != "ok":
        raise Unfinished(f"status {record.get('status')}")
    return int(record["config"]["args"].get("steps", 0))


def final_pool(run):
    """(path, pool) for the pool a finished run ended with; raises Unfinished otherwise."""
    wanted = wanted_steps(run)
    pools = glob.glob(str(run / "out" / "results" / "*" / "*_steps_pool.json"))
    if not pools:
        raise Unfinished("no saved pool")
    path = max(pools, key=pool_steps)
    if pool_steps(path) < wanted:
        raise Unfinished(f"last pool at {pool_steps(path)} of {wanted} steps")
    return path, json.loads(Path(path).read_text())


def load_frame(qlib_dir, instruments, start, end, backtrack, horizon):
    """Ensemble inputs: StockData for the test bars plus a real-time index."""
    from alphagen_qlib.stock_data import StockData
    import torch
    data = StockData(instrument=instruments, start_time=start, end_time=end,
                     max_backtrack_days=backtrack, max_future_days=horizon,
                     device=torch.device("cpu"))
    return data


def to_real_index(fake_dates, qlib_dir):
    m = pd.read_csv(Path(qlib_dir).expanduser() / "calendar_map.csv")
    real = pd.to_datetime(m["real_bar_start"], utc=True).dt.tz_convert("America/New_York")
    lookup = pd.Series(real.dt.tz_localize(None).values, index=pd.to_datetime(m["qlib_date"]))
    return pd.DatetimeIndex(lookup.loc[pd.DatetimeIndex(fake_dates)].values)


def full_close(qlib_dir, instruments):
    from qlib.data import D
    close = D.features(D.instruments(instruments), ["$close"])["$close"].unstack(0)
    close.index = to_real_index(close.index, qlib_dir)
    close.columns = [c.upper() for c in close.columns]
    return close.sort_index()


def forward(px, horizon, same_day):
    """Return over the next `horizon` bars; with same_day, none that crosses the close."""
    fwd = px.shift(-horizon) / px - 1
    if same_day:
        day = pd.Series(px.index.date, index=px.index)
        fwd = fwd.where(day.eq(day.shift(-horizon)), axis=0)
    return fwd


def score(signal, px, br, costs, test_start, horizon):
    """Rank IC on every bar; portfolio rebalanced every `horizon` bars within each day."""
    fwd_day = forward(px, horizon, same_day=True)
    fwd_all = forward(px, horizon, same_day=False)
    signal = signal.reindex(index=px.index, columns=px.columns)
    test = px.index >= pd.Timestamp(test_start)
    ic = br.rank_ic(signal, fwd_day)[test].dropna()
    ic_all = br.rank_ic(signal, fwd_all)[test].dropna()
    sample = ic.iloc[::horizon]  # overlapping targets overstate t
    # Trade at bars 0, h, 2h, ... of each day and hold h bars; a slot whose holding
    # period would cross the close stays flat, like the baselines' last bar.
    slot = pd.Series(range(len(px)), index=px.index).groupby(px.index.date).cumcount()
    trade = test & (slot.values % horizon == 0)
    n_days = len(set(px.index[test].date))
    # Rows with a target are holding periods; the rest close the book for the day.
    held = fwd_day[trade].notna().sum(axis=1).ge(br.MIN_STOCKS)
    row = {"horizon": horizon, "n_bars": int(ic.size), "rank_ic": ic.mean(),
           "t": sample.mean() / sample.std() * np.sqrt(sample.size),
           "rank_ic_incl_overnight": ic_all.mean()}
    for cost in costs:
        gross, net, turnover = br.long_short(signal[trade], fwd_day[trade], cost)
        ppy = len(gross) / (n_days / 252)
        row["sharpe_gross"] = br.sharpe(gross, ppy)
        row[f"sharpe_net_{cost:g}bp"] = br.sharpe(net, ppy)
        row["turnover_per_trade"] = turnover.mean()
        row["holding_periods_per_day"] = held.sum() / n_days
        row["gross_bp_per_trade"] = 1e4 * gross.mean()
        row["breakeven_bp"] = 1e4 * gross.mean() / turnover.mean()
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--bars", default="5min")
    parser.add_argument("--qlib-dir", default=None)
    parser.add_argument("--semis-research", default="~/Documents/semis-research")
    parser.add_argument("--costs", default="0,0.5,1,2", help="bps per unit turnover")
    parser.add_argument("--test-start", default="2026-01-01")
    parser.add_argument("--backtrack", type=int, default=100)
    parser.add_argument("--horizon", type=int, default=1, help="bars ahead, as trained")
    parser.add_argument("--name", default=None, help="config name; default semis_<bars>")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    qlib_dir = args.qlib_dir or f"~/.qlib/qlib_data/us_semis_{args.bars}"
    costs = [float(c) for c in args.costs.split(",")]

    sys.path.insert(0, str(Path(args.semis_research).expanduser()))
    import baseline_reversal as br
    from alphagen.data.parser import parse_expression
    from alphagen.data.expression import Feature, FeatureType, Ref
    from alphagen_qlib.calculator import QLibStockDataCalculator
    from alphagen_qlib.stock_data import initialize_qlib
    from rl_semis import plan_segments

    initialize_qlib(str(Path(qlib_dir).expanduser()))
    h = args.horizon
    name = args.name or f"semis_{args.bars}"
    _, _, t_start, t_end = plan_segments(qlib_dir, args.test_start, args.backtrack, h)
    data = load_frame(qlib_dir, "semis", t_start, t_end, args.backtrack, h)
    close = Feature(FeatureType.CLOSE)
    calc = QLibStockDataCalculator(data, Ref(close, -h) / close - 1)
    dates = data._dates[args.backtrack:-h]
    index = to_real_index(dates, qlib_dir)
    stocks = [s.upper() for s in data.stock_ids]
    px = full_close(qlib_dir, "semis")

    rows = [dict(name="reversal_1bar", seed="", **score(-(px / px.shift(1) - 1), px, br,
                                                         costs, args.test_start, h))]
    if h > 1:
        rows.append(dict(name=f"reversal_{h}bar", seed="", **score(
            -(px / px.shift(h) - 1), px, br, costs, args.test_start, h)))
    run_id = re.compile(rf"\d{{8}}T\d{{6}}_{re.escape(name)}_s\d+")  # <time>_<config>_s<seed>
    runs = sorted(p for p in (ROOT / "runs").iterdir() if p.is_dir() and run_id.fullmatch(p.name))
    for run in runs:
        try:
            path, pool = final_pool(run)
        except Unfinished as reason:
            print(f"skipped {run.name}: {reason}", flush=True)
            continue
        exprs = [parse_expression(e) for e in pool["exprs"]]
        alpha = calc.make_ensemble_alpha(exprs, pool["weights"]).numpy()
        signal = pd.DataFrame(alpha, index=index, columns=stocks)
        seed = run.name.rsplit("_s", 1)[1]
        rows.append(dict(name="alphagen", seed=seed, **score(signal, px, br, costs,
                                                            args.test_start, h)))
        print(f"scored {run.name} ({Path(path).name})", flush=True)

    table = pd.DataFrame(rows)
    out = Path(args.out) if args.out else ROOT / "results" / f"{name}_scored.csv"
    table.to_csv(out, index=False)
    pd.set_option("display.width", 200)
    shown = table.copy()
    for col in ("rank_ic", "rank_ic_incl_overnight"):
        shown[col] = 100 * shown[col]
    print(shown.round(3).to_string(index=False))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
