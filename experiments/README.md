# Experiments

One JSON file in `configs/` describes one experiment. `args` are passed to the
upstream script as `--key=value`, and it runs once per entry in `seeds`.

`data_dir` is only used for the fingerprint and the existence check. Upstream
`scripts/rl.py` hard-codes `~/.qlib/qlib_data/cn_data`, so changing `data_dir`
does not change which data the run reads.

`smoke.json` is a one-rollout pipeline check. Its numbers mean nothing.
`rl_csi300_pool20.json` uses a starting seed list; match it to the target table.
