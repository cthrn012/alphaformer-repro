# AlphaFormer reproduction

Private research repo for work with Prof. Chen. Keep it private until Prof. Chen
says otherwise.

The goal is to reproduce results from
[AlphaFormer: End-to-End Symbolic Regression of Alpha Factors with Transformers](https://proceedings.mlr.press/v328/huang26a.html)
(Huang, Peng, Ding, Li and Chen; CPAL, PMLR 328:61-82, 2026), starting with its
AlphaGen baseline. That baseline uses the public
[AlphaGen](https://github.com/ICT-FinD-Lab/alphagen) code (KDD 2023). The paper
links it under its old `RL-MLDM/alphagen` address.

## Reproduction status

Paper values are mean (std) over seeds 0-4. IC and Rank IC are percentages.

| Paper table | Universe | Method | IC | Rank IC | Sharpe | CAGR | MDD | Ours | Run IDs | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | CSI300 | AlphaGen | 5.19 (0.70) | 6.35 (0.60) | 0.76 (0.07) | 0.13 (0.01) | -0.23 (0.04) | | | Not started |
| 2 | CSI500 | AlphaGen | 3.48 (0.60) | 4.66 (0.27) | 0.65 (0.07) | 0.12 (0.01) | -0.31 (0.02) | | | Not started |
| 1 | CSI300 | AlphaFormer | 6.01 (0.32) | 6.95 (0.23) | 0.86 (0.08) | 0.15 (0.02) | -0.23 (0.04) | | | No code found |
| 2 | CSI500 | AlphaFormer | 5.34 (0.29) | 5.82 (0.34) | 0.91 (0.07) | 0.17 (0.01) | -0.29 (0.04) | | | No code found |

## Paper setup compared with upstream

| Setting | Paper | Upstream `scripts/rl.py` | Status |
| --- | --- | --- | --- |
| Seeds | 0-4 | Passed as an argument | Matches configs |
| Target | 20-day return | Same | Matches |
| Alpha pool size | 100 | Passed as an argument | Matches configs |
| Train period | 2004-01-01 to 2018-12-31 | 2012-01-01 to 2021-12-31 | **Differs** |
| Test period | 2019-01-01 to 2023-12-31 | 2022-01-01 to 2023-06-30, in 3 segments | **Differs** |
| AlphaGen training budget | Reports 60,000 factors generated | Defaults to 350,000 steps at pool size 100 | **Unclear** |
| AlphaGen code version | Not stated | Pinned to `259687e` | **Unclear** |
| Data source | Not stated beyond daily A-share data | Qlib and Baostock | **Unclear** |

Questions for the authors:

- Which AlphaGen commit and how many training steps produced Tables 1 and 2?
- Which data source covers the 2004 start?
- Section 4.5 gives the backtest period as 2022, but Figure 4 spans about 2018-2023.
  Which period produced Sharpe, CAGR and MDD?
- Is AlphaFormer's code available? No link appears in the paper or on its PMLR page.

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
python tools/run_experiment.py experiments/configs/alphagen_csi300_pool100.json
```

Commit first, so the manifest's `repo_commit` describes the code that ran.

## Known issues upstream

- **GPU required:** `scripts/rl.py` hard-codes `cuda:0`, so it will not run on a
  Mac without a change.
- **Data paths disagree:** see `data_scripts/README.md`.
- **Date splits are hard-coded:** they differ from the paper (see above), so runs
  are not comparable to Tables 1 and 2 until `rl.py` is patched.
- **Backtest metrics are not logged:** the runner records IC and Rank IC only.
- **No license file:** upstream publishes none, so its code is referenced rather
  than copied here. Resolve this before making the repo public.
