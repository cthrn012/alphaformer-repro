#!/usr/bin/env python3
"""
AlphaGen RL training on the US semis data (made by convert_to_qlib.py).

Same model and training loop as third_party/alphagen/scripts/rl.py, with the
parts that were hard-coded for Chinese CSI300 data made into options:
    qlib_dir      which Qlib folder to read      (rl.py: ~/.qlib/qlib_data/cn_data)
    instruments   stock list name                (rl.py: csi300)
    test_start    first REAL date of the test    (rl.py: fixed 2012-2023 dates)
    horizon       predict the return N bars ahead (rl.py: 20)
    device        cpu / mps / cuda               (rl.py: cuda:0, which a Mac doesn't have)
Upstream rl.py is NOT modified, so the CSI300 reproduction stays untouched.

Put this file in alphaformer-repro/tools/. Run through the experiment runner:
    .venv/bin/python tools/run_experiment.py experiments/configs/semis_1d_smoke.json
or directly (from the alphaformer-repro folder):
    PYTHONPATH=third_party/alphagen .venv/bin/python tools/rl_semis.py \
        --qlib_dir=~/.qlib/qlib_data/us_semis_1d --steps=2000

Dates: always give REAL dates (e.g. 2026-01-01). For intraday folders, which
store each bar as a fake day, they are translated with calendar_map.csv.
The train period starts automatically after the first `backtrack` bars
(AlphaGen needs that much history) and the test period ends `horizon` bars
before the data ends (the target needs future prices).
"""
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Optional, Tuple, Union

import pandas as pd


# ----------------------------------------------------------------------------
# Date helpers (no AlphaGen needed, so they can be tested on their own)
# ----------------------------------------------------------------------------
def load_calendar(qlib_dir):
    qlib_dir = Path(qlib_dir).expanduser()
    cal = pd.read_csv(qlib_dir / "calendars" / "day.txt", header=None)[0].astype(str).tolist()
    map_file = qlib_dir / "calendar_map.csv"
    if map_file.exists():
        m = pd.read_csv(map_file)
        real = pd.to_datetime(m["real_bar_start"], utc=True).dt.tz_convert("America/New_York")
        real = real.dt.tz_localize(None)
    else:
        real = pd.to_datetime(pd.Series(cal))
    return cal, real.reset_index(drop=True)


def plan_segments(qlib_dir, test_start, backtrack, horizon):
    """Return (train_start, train_end, test_start, test_end) as Qlib calendar strings."""
    cal, real = load_calendar(qlib_dir)
    first_ok = backtrack                      # need `backtrack` bars of history
    last_ok = len(cal) - 1 - horizon          # need `horizon` future bars
    t = int(real.searchsorted(pd.Timestamp(test_start)))
    if not (first_ok < t <= last_ok):
        raise SystemExit(
            f"Not enough data: train would start at bar {first_ok}, test at bar {t}, "
            f"last usable bar {last_ok}. Try a smaller --backtrack or an earlier start date.")
    seg = (cal[first_ok], cal[t - 1], cal[t], cal[last_ok])
    print(f"[semis] train: {real[first_ok]} -> {real[t - 1]}  ({t - first_ok} bars)")
    print(f"[semis] test:  {real[t]} -> {real[last_ok]}  ({last_ok - t + 1} bars)")
    print(f"[semis] qlib dates used: {seg}")
    return seg


def pick_device(name):
    import torch
    if name == "auto":
        if torch.cuda.is_available():
            name = "cuda:0"
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            name = "mps"
        else:
            name = "cpu"
    print(f"[semis] device: {name}")
    return torch.device(name)


# ----------------------------------------------------------------------------
# Training (mirrors run_single_experiment in rl.py, RL-only path)
# ----------------------------------------------------------------------------
def run_single(seed, qlib_dir, instruments, pool_capacity, steps, test_start,
               horizon, backtrack, device_name):
    from sb3_contrib.ppo_mask import MaskablePPO
    from alphagen.data.expression import Feature, FeatureType, Ref
    from alphagen.models.linear_alpha_pool import MseAlphaPool
    from alphagen.rl.env.wrapper import AlphaEnv
    from alphagen.rl.policy import LSTMSharedNet
    from alphagen.utils import reseed_everything
    from alphagen_qlib.calculator import QLibStockDataCalculator
    from alphagen_qlib.stock_data import StockData, initialize_qlib
    from scripts.rl import CustomCallback   # reuse upstream logging/checkpoints

    reseed_everything(seed)
    initialize_qlib(str(Path(qlib_dir).expanduser()))
    device = pick_device(device_name)
    train_start, train_end, t_start, t_end = plan_segments(qlib_dir, test_start, backtrack, horizon)

    close = Feature(FeatureType.CLOSE)
    target = Ref(close, -horizon) / close - 1

    def dataset(start, end):
        return StockData(instrument=instruments, start_time=start, end_time=end,
                         max_backtrack_days=backtrack, max_future_days=horizon,
                         device=device)

    calc_train = QLibStockDataCalculator(dataset(train_start, train_end), target)
    calc_test = QLibStockDataCalculator(dataset(t_start, t_end), target)

    pool = MseAlphaPool(capacity=pool_capacity, calculator=calc_train,
                        ic_lower_bound=None, l1_alpha=5e-3, device=device)

    label = Path(qlib_dir).expanduser().name
    timestamp = datetime.now().strftime("%Y%m%d%H%M%S")
    name_prefix = f"{label}_h{horizon}_{pool_capacity}_{seed}_{timestamp}_rl"
    save_path = os.path.join("./out/results", name_prefix)
    os.makedirs(save_path, exist_ok=True)

    env = AlphaEnv(pool=pool, device=device, print_expr=True)
    callback = CustomCallback(save_path=save_path, test_calculators=[calc_test], verbose=1)
    model = MaskablePPO(
        "MlpPolicy", env,
        policy_kwargs=dict(
            features_extractor_class=LSTMSharedNet,
            features_extractor_kwargs=dict(n_layers=2, d_model=128, dropout=0.1, device=device),
        ),
        gamma=1., ent_coef=0.01, batch_size=128,
        tensorboard_log="./out/tensorboard", device=device, verbose=1,
    )
    model.learn(total_timesteps=steps, callback=callback, tb_log_name=name_prefix)
    callback.show_pool_state()
    # Completion marker for tools/score_semis.py, so finished runs are recognised
    # without run_experiment.py's manifest.
    with open("./out/done.json", "w") as handle:
        json.dump({"steps": steps, "num_timesteps": int(model.num_timesteps),
                   "save_path": save_path}, handle)
    print(f"[semis] saved to {save_path}")


def main(
    random_seeds: Union[int, Tuple[int, ...]] = 0,
    qlib_dir: str = "~/.qlib/qlib_data/us_semis_1d",
    instruments: str = "semis",
    pool_capacity: int = 10,
    steps: Optional[int] = None,
    test_start: str = "2026-01-01",
    horizon: int = 1,
    backtrack: int = 100,
    device: str = "auto",
):
    """
    :param random_seeds: one seed or a tuple of seeds
    :param qlib_dir: Qlib folder from convert_to_qlib.py
    :param instruments: stock list name (convert_to_qlib.py writes "semis")
    :param pool_capacity: max number of alphas kept
    :param steps: RL steps (default 200k for pool 10, like rl.py); use ~2000 to test
    :param test_start: first real date of the test period
    :param horizon: predict the return this many bars ahead (1 = same as baselines)
    :param backtrack: bars of history AlphaGen may use (rl.py default 100)
    :param device: auto, cpu, mps or cuda:0
    """
    if isinstance(random_seeds, int):
        random_seeds = (random_seeds,)
    default_steps = {10: 200_000, 20: 250_000, 50: 300_000, 100: 350_000}
    n_steps = int(steps) if steps is not None else default_steps.get(int(pool_capacity), 200_000)
    for s in random_seeds:
        run_single(int(s), qlib_dir, instruments, int(pool_capacity), n_steps,
                   str(test_start), int(horizon), int(backtrack), device)


if __name__ == "__main__":
    import fire
    fire.Fire(main)
