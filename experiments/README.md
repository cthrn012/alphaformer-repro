# Experiments

One JSON file in `configs/` describes one experiment. `args` are passed to the
upstream script as `--key=value`, and it runs once per entry in `seeds`.

`data_dir` is only used for the fingerprint and the existence check. Upstream
`scripts/rl.py` hard-codes `~/.qlib/qlib_data/cn_data`, so changing `data_dir`
does not change which data the run reads.

`smoke.json` is a one-rollout pipeline check. Its numbers mean nothing.
`alphagen_csi300_pool100.json` and `alphagen_csi500_pool100.json` use the paper's
seeds and pool size. Do not report them against Tables 1 and 2 yet: upstream's
date splits still differ from the paper's (see the main README).
