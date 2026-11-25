#!/usr/bin/env python3
"""Train AlphaGen with the settings upstream's scripts/rl.py hard-codes exposed.

Upstream fixes the device (cuda:0), the data path and the date splits inside
run_single_experiment, and third_party/alphagen stays unmodified. This script
keeps upstream's classes and defaults and makes only those settings arguments.
It also adds a factor budget, because the paper counts generated factors while
upstream counts tokens.

Run it through tools/run_experiment.py, which sets PYTHONPATH to the submodule.
Writes summary.json (pool formulas, weights, IC and Rank IC) to the current
directory.
"""
import json
import os
import time
from typing import Optional

import fire
import torch
from sb3_contrib.ppo_mask import MaskablePPO

from alphagen.data.expression import Feature, Ref
from alphagen.data.parser import parse_expression
from alphagen.models.linear_alpha_pool import MseAlphaPool
from alphagen.rl.env.wrapper import AlphaEnv
from alphagen.rl.policy import LSTMSharedNet
from alphagen.utils import reseed_everything
from alphagen_qlib.calculator import QLibStockDataCalculator
from alphagen_qlib.stock_data import FeatureType, StockData, initialize_qlib
from scripts.rl import CustomCallback


class BudgetCallback(CustomCallback):
    """Upstream's callback, stopping once max_factors expressions were evaluated."""

    def __init__(self, *args, max_factors: Optional[int] = None, **kwargs):
        super().__init__(*args, **kwargs)
        self.max_factors = max_factors

    def _on_step(self) -> bool:
        return self.max_factors is None or self.pool.eval_cnt < self.max_factors


def main(
    random_seeds: int = 0,
    instruments: str = "csi300",
    pool_capacity: int = 10,
    steps: int = 2048,
    max_factors: Optional[int] = None,
    train_start: str = "2012-01-01",
    train_end: str = "2021-12-31",
    test_start: str = "2022-01-01",
    test_end: str = "2023-06-30",
    data_dir: str = "~/.qlib/qlib_data/cn_data",
    device: str = "cpu",
    learning_rate: float = 3e-4,
    resume_from: Optional[str] = None,
    horizon: int = 20,
):
    """
    :param random_seeds: One seed; named to match tools/run_experiment.py
    :param steps: Total PPO timesteps (one token per step)
    :param max_factors: Stop after this many evaluated expressions, if set
    :param learning_rate: 3e-4 is what upstream gets from the SB3 default
    :param horizon: Target is the return over the next `horizon` days (upstream: 20;
        1 for the next-day setup of DCSA/FinD3/Hermes)
    :param resume_from: Checkpoint prefix such as runs/<id>/out/checkpoints/38912_steps.
        Loads <prefix>.zip (PPO weights and optimizer) and <prefix>_pool.json (formulas
        and weights), then trains until `steps` in total. Random-number state and the
        pool's eval_cnt are not restored, so a resumed run is not bit-identical to an
        uninterrupted one.
    """
    seed = int(random_seeds)
    started = time.time()
    reseed_everything(seed)
    initialize_qlib(data_dir)
    torch_device = torch.device(device)

    close = Feature(FeatureType.CLOSE)
    target = Ref(close, -int(horizon)) / close - 1

    def calculator(start: str, end: str) -> QLibStockDataCalculator:
        data = StockData(instrument=instruments, start_time=start, end_time=end,
                         device=torch_device)
        print(f"[data] {start}..{end}: {data.n_days} days, {data.n_stocks} stocks")
        return QLibStockDataCalculator(data, target)

    train = calculator(train_start, train_end)
    test = calculator(test_start, test_end)
    data_seconds = time.time() - started

    pool = MseAlphaPool(capacity=pool_capacity, calculator=train,
                        ic_lower_bound=None, l1_alpha=5e-3, device=torch_device)
    env = AlphaEnv(pool=pool, device=torch_device, print_expr=False)
    callback = BudgetCallback(save_path="./out/checkpoints", test_calculators=[test],
                              verbose=1, max_factors=max_factors)
    if resume_from:
        resume_from = os.path.expanduser(resume_from)
        with open(resume_from + "_pool.json") as handle:
            saved = json.load(handle)
        pool.force_load_exprs([parse_expression(e) for e in saved["exprs"]], saved["weights"])
        model = MaskablePPO.load(resume_from + ".zip", env=env, device=torch_device,
                                 tensorboard_log="./out/tensorboard")
        print(f"[resume] {resume_from}: {model.num_timesteps} steps, pool {pool.size}")
        model.learn(total_timesteps=max(steps - model.num_timesteps, 0), callback=callback,
                    tb_log_name="run", reset_num_timesteps=False)
    else:
        model = MaskablePPO(
            "MlpPolicy", env,
            policy_kwargs=dict(
                features_extractor_class=LSTMSharedNet,
                features_extractor_kwargs=dict(n_layers=2, d_model=128, dropout=0.1,
                                               device=torch_device),
            ),
            learning_rate=learning_rate, gamma=1., ent_coef=0.01, batch_size=128,
            tensorboard_log="./out/tensorboard", device=torch_device, verbose=1,
        )
        model.learn(total_timesteps=steps, callback=callback, tb_log_name="run")

    # The pool can change after the last rollout's test, so score it once more.
    train_ic, train_rank_ic = pool.test_ensemble(train)
    test_ic, test_rank_ic = pool.test_ensemble(test)
    summary = {
        "seed": seed,
        "horizon": int(horizon),
        "timesteps": model.num_timesteps,
        "factors_evaluated": pool.eval_cnt,
        "pool_size": pool.size,
        "train": {"ic": train_ic, "rank_ic": train_rank_ic, "days": train.data.n_days,
                  "stocks": train.data.n_stocks},
        "test": {"ic": test_ic, "rank_ic": test_rank_ic, "days": test.data.n_days,
                 "stocks": test.data.n_stocks},
        "data_load_seconds": round(data_seconds, 1),
        "total_seconds": round(time.time() - started, 1),
        "formulas": [{"weight": float(pool.weights[i]), "expr": str(pool.exprs[i]),
                      "train_ic": float(pool.single_ics[i])} for i in range(pool.size)],
    }
    with open("summary.json", "w") as handle:
        json.dump(summary, handle, indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k != "formulas"}, indent=2))
    for formula in summary["formulas"]:
        print(f"{formula['weight']:+.4f}  {formula['expr']}")
    # Same layout as the SB3 table, so tools/run_experiment.py records final values.
    print(f"|    ic_mean | {test_ic:.6f} |")
    print(f"|    rank_ic_mean | {test_rank_ic:.6f} |")
    os.makedirs("out", exist_ok=True)


if __name__ == "__main__":
    fire.Fire(main)
