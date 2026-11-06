# AlphaGen reproduction

Private research repo for work with Prof. Chen. Keep it private until Prof. Chen
says otherwise.

The goal is to reproduce baseline results using the public
[AlphaGen](https://github.com/ICT-FinD-Lab/alphagen) code (KDD 2023, *Generating
Synergistic Formulaic Alpha Collections via Reinforcement Learning*).

## Reproduction status

Target paper: TBD

| Table | Method | Setting | Metric | Paper | Ours (mean ± std, seeds) | Run IDs | Status |
| --- | --- | --- | --- | --- | --- | --- | --- |
| TBD | | | | | | | Not started |

## Layout

| Path | Purpose |
| --- | --- |
| `third_party/alphagen/` | Upstream code, pinned as a submodule. Do not edit in place. |
| `data_scripts/` | How the data was obtained, plus the data log. |
| `experiments/configs/` | One JSON file per experiment. |
| `tools/run_experiment.py` | Runs each seed and records how it was run. |
| `results/` | `runs.csv` and per-run manifests (tracked). |
| `runs/` | Logs, checkpoints and TensorBoard files (not tracked). |

## Setup

```bash
git clone --recurse-submodules <repo-url>
python tools/run_experiment.py experiments/configs/smoke.json --dry-run
python -m unittest discover -s tests
```

Upstream's dependencies are not installed by this repo. See
`third_party/alphagen/requirements.txt`; its pins are old, so expect to need an
older Python version. Set `"python"` in a config to use that environment's
interpreter.

## Running

```bash
python tools/run_experiment.py experiments/configs/rl_csi300_pool20.json
```

Commit first, so the manifest's `repo_commit` describes the code that ran.

## Known issues upstream

- **GPU required:** `scripts/rl.py` hard-codes `cuda:0`, so it will not run on a
  Mac without a change.
- **Data paths disagree:** see `data_scripts/README.md`.
- **Date splits are hard-coded:** `rl.py` trains on 2012-2021 and tests on
  2022-01 to 2023-06. Check them against the target table.
- **No license file:** upstream publishes none, so its code is referenced rather
  than copied here. Resolve this before making the repo public.
