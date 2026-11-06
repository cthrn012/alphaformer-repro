# Data

Data is not committed. Upstream names three different locations:

| Source | Path |
| --- | --- |
| Upstream README | `~/.qlib/qlib_data/cn_data_baostock_fwdadj` |
| `data_collection/fetch_baostock_data.py` writes to | `~/.qlib/qlib_data/cn_data_2024h1` |
| `scripts/rl.py` reads from | `~/.qlib/qlib_data/cn_data` |

Unless these are reconciled, `rl.py` reads the Qlib base data, not the fresh
Baostock export. Decide which one the target table needs and record it here.

## Steps

1. Download the Qlib CN data to `~/.qlib/qlib_data/cn_data` (see the Qlib docs).
2. Run the Baostock fetch from `third_party/alphagen/data_collection/`.
3. Record the source, download date and `data_fingerprint` below.

## Data log

| Date | Source | Path | Fingerprint | Notes |
| --- | --- | --- | --- | --- |
