#!/usr/bin/env python3
"""Run AlphaGen once per seed and record what is needed to reproduce each run.

    python tools/run_experiment.py experiments/configs/smoke.json --dry-run
    python tools/run_experiment.py experiments/configs/smoke.json

Each seed gets runs/<run_id>/ (log + upstream outputs, not tracked), a tracked
manifest in results/manifests/, and one row in results/runs.csv.
"""
import argparse
import csv
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CSV_FIELDS = [
    "run_id", "config", "seed", "status", "ic_mean", "rank_ic_mean",
    "repo_commit", "repo_dirty", "alphagen_commit", "alphagen_dirty",
    "data_fingerprint", "started_at", "finished_at", "runtime_seconds",
]


def git(cwd, *args):
    out = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True)
    return out.stdout.strip() if out.returncode == 0 else None


def git_state(path, *status_filter):
    """Return (commit, dirty). results/ is excluded so logging can't dirty a run."""
    status = git(path, "status", "--porcelain", "--", ".", *status_filter)
    return git(path, "rev-parse", "HEAD"), None if status is None else bool(status)


def fingerprint_data(data_dir):
    """Cheap fingerprint from relative paths and sizes; contents are not read."""
    data_dir = Path(data_dir).expanduser()
    if not data_dir.is_dir():
        return None
    digest = hashlib.sha256()
    for path in sorted(p for p in data_dir.rglob("*") if p.is_file()):
        digest.update(f"{path.relative_to(data_dir)}:{path.stat().st_size}\n".encode())
    return digest.hexdigest()[:16]


def parse_metrics(log_text):
    """Last test metrics from the stable-baselines3 table in the run's stdout."""
    metrics = {}
    for key in ("ic_mean", "rank_ic_mean"):
        found = re.findall(rf"\|\s+{key}\s+\|\s+(\S+)\s+\|", log_text)
        metrics[key] = found[-1] if found else ""
    return metrics


def build_command(config, seed, alphagen_dir):
    command = [config.get("python", sys.executable),
               str(alphagen_dir / config["script"]), f"--random_seeds={seed}"]
    command += [f"--{key}={value}" for key, value in config.get("args", {}).items()]
    return command


def pip_freeze(python):
    out = subprocess.run([python, "-m", "pip", "freeze"], capture_output=True, text=True)
    return out.stdout.splitlines() if out.returncode == 0 else []


def append_csv(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    is_new = not path.exists()
    with path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        if is_new:
            writer.writeheader()
        writer.writerow(row)


def run_seed(config, config_path, seed, root=ROOT, dry_run=False):
    alphagen_dir = root / "third_party" / "alphagen"
    now = datetime.now(timezone.utc)
    run_id = f"{now:%Y%m%dT%H%M%S}_{config['name']}_s{seed}"
    command = build_command(config, seed, alphagen_dir)
    repo_commit, repo_dirty = git_state(root, ":!results")
    alphagen_commit, alphagen_dirty = git_state(alphagen_dir)
    manifest = {
        "run_id": run_id, "config_path": str(config_path), "config": config,
        "seed": seed, "command": command, "status": "dry_run",
        "repo_commit": repo_commit, "repo_dirty": repo_dirty,
        "alphagen_commit": alphagen_commit, "alphagen_dirty": alphagen_dirty,
        "data_dir": config["data_dir"],
        "data_fingerprint": fingerprint_data(config["data_dir"]),
        "python": platform.python_version(), "platform": platform.platform(),
        "started_at": now.isoformat(),
    }
    if dry_run:
        print(json.dumps(manifest, indent=2))
        return manifest
    if manifest["data_fingerprint"] is None:
        raise SystemExit(f"Data directory not found: {config['data_dir']}")

    run_dir = root / "runs" / run_id
    run_dir.mkdir(parents=True)
    env = dict(os.environ, PYTHONPATH=str(alphagen_dir))
    # Upstream writes to ./out, so running here keeps outputs inside this run.
    with (run_dir / "stdout.log").open("w") as log:
        process = subprocess.run(command, cwd=run_dir, env=env, stdout=log,
                                 stderr=subprocess.STDOUT)
    log_text = (run_dir / "stdout.log").read_text(errors="replace")
    metrics = parse_metrics(log_text)
    finished = datetime.now(timezone.utc)
    manifest.update(
        status="ok" if process.returncode == 0 else "failed",
        exit_code=process.returncode,
        finished_at=finished.isoformat(),
        runtime_seconds=round((finished - now).total_seconds(), 1),
        metrics=metrics,
        packages=pip_freeze(command[0]),
    )
    manifests = root / "results" / "manifests"
    manifests.mkdir(parents=True, exist_ok=True)
    (manifests / f"{run_id}.json").write_text(json.dumps(manifest, indent=2) + "\n")
    append_csv(root / "results" / "runs.csv", {
        "run_id": run_id, "config": config["name"], "seed": seed,
        **{key: manifest[key] for key in CSV_FIELDS[3:4] + CSV_FIELDS[6:]}, **metrics,
    })
    print(f"{run_id}: {manifest['status']} {metrics}")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("--dry-run", action="store_true",
                        help="print the manifests without launching anything")
    parser.add_argument("--seeds", default=None,
                        help="comma-separated seeds to run instead of the config's, "
                             "e.g. to run seeds in parallel from separate shells")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    seeds = ([int(s) for s in args.seeds.split(",")] if args.seeds
             else config["seeds"])
    results = [run_seed(config, args.config, seed, dry_run=args.dry_run)
               for seed in seeds]
    return 1 if any(r["status"] == "failed" for r in results) else 0


if __name__ == "__main__":
    sys.exit(main())
