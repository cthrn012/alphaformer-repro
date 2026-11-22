#!/usr/bin/env python3
"""Show training progress for AlphaGen runs, one row per PPO rollout.

    .venv/bin/python tools/progress.py            # newest run
    .venv/bin/python tools/progress.py sp500_pool100   # every run whose name contains this

Reads runs/<run_id>/stdout.log. IC values are in percent. "train IC" is the pool's
ensemble IC on the training period, "test IC" and "test RankIC" on the test period.
"""
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FIELDS = {"total_timesteps": "steps", "size": "pool", "eval_cnt": "factors",
          "best_ic_ret": "train IC", "ic_mean": "test IC", "rank_ic_mean": "test RankIC"}
ROW = re.compile(r"^\|\s+(\w+)\s+\|\s+(\S+)")


def rollouts(log):
    current, rows = {}, []
    for line in log.read_text(errors="replace").splitlines():
        match = ROW.match(line)
        if match and match.group(1) in FIELDS:
            current[match.group(1)] = float(match.group(2))
            if match.group(1) == "total_timesteps":
                rows.append(current)
                current = {}
    return rows


def show(run):
    log = run / "stdout.log"
    rows = rollouts(log) if log.exists() else []
    age = (time.time() - log.stat().st_mtime) / 60 if log.exists() else None
    print(f"\n== {run.name}  (log updated {age:.0f} min ago)" if age is not None
          else f"\n== {run.name}  (no log yet)")
    if not rows:
        print("   no finished rollouts yet")
        return
    print("   " + "  ".join(f"{h:>11}" for h in FIELDS.values()))
    for row in rows:
        cells = []
        for key in FIELDS:
            value = row.get(key, float("nan"))
            cells.append(f"{100 * value:11.2f}" if "ic" in key else f"{value:11.0f}")
        print("   " + "  ".join(cells))


def main():
    runs = sorted(p for p in (ROOT / "runs").iterdir() if p.is_dir())
    if len(sys.argv) > 1:
        runs = [r for r in runs if sys.argv[1] in r.name]
    else:
        runs = runs[-1:]
    if not runs:
        print("no matching runs in runs/")
        return 1
    for run in runs:
        show(run)
    return 0


if __name__ == "__main__":
    sys.exit(main())
