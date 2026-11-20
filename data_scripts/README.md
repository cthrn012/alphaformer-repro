# Data

Data is not committed. Upstream names three different locations:

| Source | Path |
| --- | --- |
| Upstream README | `~/.qlib/qlib_data/cn_data_baostock_fwdadj` |
| `data_collection/fetch_baostock_data.py` writes to | `~/.qlib/qlib_data/cn_data_2024h1` |
| `scripts/rl.py` reads from | `~/.qlib/qlib_data/cn_data` |

Unless these are reconciled, `rl.py` reads the Qlib base data, not the fresh
Baostock export. Decide which one the target table needs and record it here.

## Steps used here

The official Qlib download (step 1 in upstream's instructions) now fails with HTTP 409,
so this repo builds everything from Baostock:

```bash
.venv/bin/python data_scripts/fetch_baostock_index.py --start 2019-01-01 --end 2022-07-01
.venv/bin/python tools/check_data.py --start 2019-07-01 --end 2022-06-30
```

This writes Qlib data to `~/.qlib/qlib_data/cn_data_baostock_index` and raw downloads
to `data/baostock/` (not tracked). Start membership at least 100 trading days before
the training start, because AlphaGen looks back that far. Rerunning with a wider
window only downloads the new stocks. See `docs/REPRO_LOG.md` for caveats.

## Data log

| Date | Source | Path | Fingerprint | Notes |
| --- | --- | --- | --- | --- |

## S&P 500 (Yahoo Finance)

```bash
uv run --no-project --python 3.12 --with yfinance==1.8.0 --with lxml --with html5lib \
    data_scripts/fetch_sp500_yahoo.py --start 2011-01-01
.venv/bin/python data_scripts/dump_qlib.py
.venv/bin/python tools/check_data.py --data-dir ~/.qlib/qlib_data/us_sp500_1d \
    --index sp500 --start 2012-01-01 --end 2026-09-30
```

Current members only (survivorship bias). See `docs/REPRO_LOG.md`.
