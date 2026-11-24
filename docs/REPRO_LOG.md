# Reproduction log

Running AlphaGen as the baseline for reproducing AlphaFormer (Huang et al., CPAL 2026).
Newest entries first. Each run's command, packages, commits and seed are also in
`results/manifests/<run_id>.json`, and one row per run is in `results/runs.csv`.

## Status for Thursday

| Step | Status |
| --- | --- |
| 1. Environment | Done. `./setup.sh` builds it from `requirements.lock.txt` |
| 2. Data | **Blocked.** Baostock blacklisted this machine during the fetch (see Runs) |
| 3. Tiny run | Not run yet. Needs data. Config ready: `experiments/configs/first_run_tiny.json` |
| 4. Paper comparison | Not started |

## Fixed facts

| Item | Value |
| --- | --- |
| AlphaGen commit | `259687e8f316994426416c530a94842a2fe6405e` (submodule, unmodified) |
| Machine | Apple Silicon Mac, arm64, 18 cores, 36 GB RAM, no CUDA. Runs use CPU |
| Python | 3.8.20 (installed by uv) |
| Key packages | torch 2.0.1, pyqlib 0.9.6, stable-baselines3 2.0.0, sb3-contrib 2.0.0, numpy 1.23.5, pandas 1.5.3, baostock 0.9.4 |
| Full pin list | `requirements.lock.txt` |

## Environment: what differs from upstream and why

AlphaGen's README pins no Python version. Its `requirements.txt` cannot be
installed as written on this machine, or in some cases on any machine:

| Upstream | Used here | Why |
| --- | --- | --- |
| `qlib==0.0.2.dev20` | `pyqlib==0.9.6` | The upstream pin is an **unrelated 14 KB PyPI package** from 2018 ("Q Engineering"). Microsoft Qlib is published as `pyqlib`. 0.9.6 is the first release with Apple Silicon wheels |
| `baostock==0.8.8` | `baostock==0.9.4` | 0.8.8 is hardwired to `www.baostock.com:10030`, which no longer answers. 0.9.x uses `public-api.baostock.com` |
| `numpy==1.20.1`, `pandas==1.2.4`, `matplotlib==3.3.4` | 1.23.5, 1.5.3, 3.7.5 | No arm64 wheels for the old versions. These are the newest versions that keep Python 3.8 and pandas 1.x behaviour |
| none | `tokentrim`, `dataclasses-json` | Imported by `alphagen_llm` and needed to import `scripts/rl.py`, but missing from upstream's list |
| conda env | uv venv in `.venv` | conda is not installed here. Pinned packages are the same either way |

## Code: what differs from upstream `scripts/rl.py`

`tools/rl_repro.py` reuses upstream's classes and callback unchanged. It only turns
hard-coded values into arguments:

| Setting | Upstream | `tools/rl_repro.py` |
| --- | --- | --- |
| Device | `cuda:0` | argument, `cpu` here |
| Data path | `~/.qlib/qlib_data/cn_data` | argument |
| Date splits | train 2012–2021, test 2022-01 to 2023-06 in 3 parts | arguments, one test period |
| Learning rate | SB3 default 3e-4 | argument. **The paper's Table 11 says 0.001** |
| Budget | PPO timesteps (one token each) | timesteps, plus optional `max_factors` |
| Expression printing | on | off (no effect on results) |

"Factors" in the paper (60,000 for AlphaGen) is taken here to mean `pool.eval_cnt`,
the number of valid, new expressions scored. The paper does not define it for
AlphaGen.

## Data

Upstream's README says to take index metadata from the official Qlib dataset and
prices from Baostock. The official Qlib download now returns HTTP 409, and Qlib's
README says it is "disabled temporarily". So `data_scripts/fetch_baostock_index.py`
takes both prices and index membership from Baostock:

- Fetches only stocks that were in the index during the window, including later
  delisted ones. Upstream fetches all A-shares with 40 workers.
- Each stock goes through upstream's own `_download_stock_data_job`, so the
  adjustment matches (back-adjusted, rescaled at 2009-01-01, volume divided by the
  factor, vwap = amount / volume).
- Membership is sampled on 1 January and 1 July, so changes can show up to about
  three weeks late.
- Baostock sometimes hangs without a timeout or resets the connection. The script
  uses hard deadlines and retries, and resumes where it stopped.

## Mismatches with the paper

| # | Issue | Effect |
| --- | --- | --- |
| 1 | Paper trains from 2004-01-01, but **Baostock has no CSI300 membership before 2006-07-01**, and the index launched in April 2005 | The 2004–2006 part of the paper's training window cannot be rebuilt from this source. Ask the authors |
| 2 | Paper learning rate 0.001 vs upstream 3e-4 | Use 0.001 for paper-comparison runs |
| 3 | Paper's AlphaGen budget is "60,000 factors", upstream counts timesteps | Use `max_factors=60000` for paper runs |
| 4 | Paper does not name its data source | Ours is Baostock; differences in adjustment or membership could move IC |
| 5 | Backtest period: text says 2022, Figure 4 spans 2018–2023 | Backtest metrics not attempted yet |

## Runs

### 2026-11-23: LightGBM on 5-minute semis (ML baseline vs AlphaGen)

`tools/lgbm_semis.py`: Qlib Alpha158 features computed on the 5-minute bars (its 5–60
windows are bars here), normalized on the training period, label
`Ref($close, -h) / $close - 1` z-scored per bar. Same train bars as AlphaGen
(2024-11-04 to 2025-12-31, 22,418 bars) and the same scorer (`score_semis.score`).
Two variants, 3 seeds each:

- **1000 rounds**: Table 11 settings as in `ml_baselines.py`, no early stopping.
- **Early stopped**: train to 2025-10-31, stop on 2025-11-01 to 2025-12-31 (50-round
  patience). Stopped after 14–31 rounds at h=1 and 1–4 rounds at h=12.

Means over seeds (AlphaGen: 5 seeds; t for model rows is the mean per-seed t).

| Horizon | Signal | Rank IC % (t) | Gross Sharpe | Net Sharpe 0.5 / 1 / 2 bp | Breakeven bp |
| --- | --- | --- | --- | --- | --- |
| 1 bar | 1-bar reversal | 2.31 (8.1) | 3.05 | -6.3 / -15.6 / -34.3 | 0.16 |
| 1 bar | LightGBM, 1000 rounds | 1.07 (4.1) | 3.31 | -6.1 / -15.6 / -34.3 | 0.18 |
| 1 bar | LightGBM, early stopped | 2.31 (8.8) | 5.58 | -4.6 / -14.7 / -34.9 | 0.28 |
| 1 bar | AlphaGen | **3.49 (12.6)** | **7.12** | -2.3 / -11.8 / -30.6 | **0.38** |
| 12 bars | 12-bar reversal | 1.25 (1.3) | 1.66 | 0.9 / 0.1 / -1.4 | 1.08 |
| 12 bars | LightGBM, 1000 rounds | 0.13 (-0.8) | -0.40 | -1.3 / -2.1 / -3.8 | -0.24 |
| 12 bars | LightGBM, early stopped | 0.09 (0.6) | 0.54 | -0.2 / -0.9 / -2.4 | 0.35 |
| 12 bars | AlphaGen | **1.51 (1.8)** | **1.87** | 1.2 / 0.6 / -0.7 | **1.48** |

Per seed Rank IC: LightGBM 1000 rounds 1.19 / 0.75 / 1.26 (h=1), -0.05 / 0.37 / 0.05
(h=12); early stopped 2.46 / 2.29 / 2.17 (h=1), 0.47 / 0.08 / -0.30 (h=12).

- AlphaGen beats LightGBM at both horizons on every metric. At h=1 the best LightGBM
  only matches 1-bar reversal on Rank IC (higher gross Sharpe); at h=12 it finds
  nothing, and early stopping picks 1–4 trees.
- 1000 rounds overfits the noisy intraday label; early stopping roughly doubles h=1
  Rank IC. The early-stopped variant trains on two fewer months than AlphaGen.
- Caveats: Alpha158 was designed for daily bars; no hyperparameter tuning beyond
  early stopping. AlphaGen's search printed test IC during training (not used for
  selection, but visible).
- Outputs: `results/semis_5min_h{1,12}_lgbm[_es]_scored.csv`.

### 2026-11-22: 5-minute bars, 1-hour target: results after costs

All 5 seeds finished (200,704 steps each). Scored with
`tools/score_semis.py --horizon 12 --name semis_5min_h12` on the same test bars as
below (14,586 bars with a same-day 12-bar target). Output:
`results/semis_5min_h12_scored.csv`. The scorer's Rank IC including overnight matches
what each seed reported during training.

| Signal | Rank IC % (t; AlphaGen: mean per-seed t) | Gross Sharpe | Net Sharpe 0.5 / 1 / 2 bp | Turnover per trade | Breakeven bp |
| --- | --- | --- | --- | --- | --- |
| 1-bar reversal, held 12 bars | 0.96 (3.2) | 1.16 | 0.39 / -0.39 / -1.94 | 2.58 | 0.75 |
| 12-bar reversal | 1.25 (1.3) | 1.66 | 0.89 / 0.12 / -1.43 | 2.58 | 1.08 |
| AlphaGen, 5 seeds (mean) | 1.51 (≈1.8), range 0.23–2.25 | 1.87 | 1.24 / 0.60 / -0.67 | 1.90 | 1.48 (0.74–2.01) |

Per seed Rank IC 1.68 / 2.25 / 1.75 / 0.23 / 1.62 %, gross Sharpe 2.38 / 0.96 / 2.55 /
1.27 / 2.19, breakeven 2.01 / 0.74 / 1.96 / 1.02 / 1.67 bp.

- Trading every 12 bars raises the breakeven cost from about 0.38 bp (1-bar target) to
  about 1.5 bp, and net Sharpe stays positive at 0.5 and 1 bp on average. It is still
  negative at 2 bp, the semis-research default.
- The signal is much weaker per trade: t ≈ 2 per seed (non-overlapping bars; the
  table's ≈1.8 is the average of the five per-seed t, not a t for the 5-seed mean), and
  seed 3 found almost nothing. AlphaGen beats the 12-bar reversal on Rank IC in 4 of 5
  seeds and on gross Sharpe in 3 of 5.
- Test is about 10.5 months, so a Sharpe has a standard error of about 1. Differences
  of a few tenths between rows are not meaningful.
- Fixed in `score_semis.py`: it now skips runs without an "ok" manifest or whose last
  pool is short of the configured steps (it had scored a still-training seed).

### 2026-11-22: Running 5-minute bars with a 1-hour target

- `semis_5min_h12.json`: same as `semis_5min.json` but `horizon: 12` (next 12 bars
  = 1 hour), seeds 0–4. Run with `OMP_NUM_THREADS=3` alongside S&P 500 seed 2.
- Goal: a slower-moving signal that trades less, to raise the breakeven cost above
  the 1-bar runs' ~0.38 bp per unit of turnover.
- `tools/score_semis.py --horizon 12 --name semis_5min_h12` scores it: target is the
  12-bar return within the day, trades every 12 bars (6 per day), t from
  non-overlapping bars, reversal over 1 and 12 bars as baselines. At `--horizon 1`
  it reproduces the table below exactly.

### 2026-11-22: 5-minute semis scored like the baselines (overnight excluded, costs)

`tools/score_semis.py` loads each run's final pool, builds the ensemble signal on the
test bars (2026-01-02 to 2026-11-17, 17,017 bars) and scores it with
`semis-research/baseline_reversal.py`'s own functions: no target on each day's last
bar, long top 3 / short bottom 3 each bar, cost in bp per unit of turnover. Check: it
reproduces the reversal baseline (Rank IC 2.315%, t 8.11, net Sharpe at 2 bp -34.3).
Output: `results/semis_5min_scored.csv`.

| Signal | Rank IC % (t; AlphaGen: mean per-seed t) | Gross Sharpe | Net Sharpe 0.5 / 1 / 2 bp | Turnover per bar | Gross bp per bar |
| --- | --- | --- | --- | --- | --- |
| 1-bar reversal | 2.32 (8.1) | 3.05 | -6.3 / -15.6 / -34.3 | 2.79 | 0.46 |
| AlphaGen, 5 seeds (mean) | **3.49 (12.6)**, range 3.43–3.59 | **7.12** | -2.3 / -11.8 / -30.6 | 2.65 | 1.00 |

- Excluding the overnight bar changes AlphaGen's Rank IC by under 0.03 points, so the
  overnight jump was not the source of its edge.
- AlphaGen roughly doubles the reversal baseline's gross return per bar, with the
  same turnover. Gross Sharpe 7.1 vs 3.1.
- **Not tradable at these costs.** It earns about 1.0 bp per bar while turning the
  book over 2.65 times, so it breaks even at about 0.38 bp per unit of turnover.
  Net Sharpe is negative at 0.5 bp and above.
- Next: lower turnover. Options: train on a longer target on 5-minute bars (e.g. the
  next 12 bars = 1 hour), hold positions for several bars, or trade only when the
  signal is strong. Then re-score with this script.

### 2026-11-22: Semis results so far; S&P 500 queued to resume

Test 2026-01-02 to 2026-11-17, pool 10, 200k steps, next-bar target.

| Bars | Seeds | Test IC % | Test Rank IC % | Reversal baseline Rank IC % |
| --- | --- | --- | --- | --- |
| 1h | 0–4 done | -0.08 (mean; -1.20 to 0.42) | 0.10 (mean; -0.72 to 0.35) | 1.77 |
| 5min | 0 done, 1–4 running | 3.45 (seed 0) | 3.40 (seed 0) | 2.32 |

- 1h: inside the ±1.6% noise band in every seed; train IC ~7%. Overfits.
- 5min: seed 0 clearly above the baseline; train IC 5.18% vs test 3.45%. Still to do:
  score without the overnight bar and after trading costs, as the baselines do.
- `tools/rl_repro.py --resume_from=<checkpoint prefix>` reloads PPO weights,
  optimizer and the saved pool, then trains to `steps`. RNG state and `eval_cnt`
  are not restored. Tested on 1h semis (2,048 → 4,096 steps).
- Queued after semis: `sp500_pool100_50k_s0_resume.json` (seed 0 from 38,912 to
  51,200 steps), then `sp500_pool100_50k.json` (seeds 1–2).

### 2026-11-21: Switched the CPU to intraday semis (S&P 500 paused)

- **S&P 500 AlphaGen stopped** at seed 0, 38,912 of 51,200 steps (checkpoint
  `runs/20261120T093006_sp500_pool100_s0/out/checkpoints/38912_steps_pool.json`,
  test IC 6.12%, Rank IC 1.32%). Seeds 1–2 never started. The Mac slept for ~17.5 h
  on battery with the lid closed; `caffeinate` cannot prevent that.
- **Why intraday semis:** the semis question (`~/Documents/semis-research`) is about
  1-minute-derived bars for 10 chip stocks. The earlier "unmeasurable" verdict was
  for daily bars only. On 1-hour bars (1,546 test bars) the random-factor noise band
  is **±1.6%** (`tools/diagnose_factors.py`, 200 draws), vs ±4.5% daily. 5-minute
  bars have 17,237 test bars.
- New Qlib folders from `semis-research/convert_to_qlib.py`: `us_semis_1h`
  (3,569 bars), `us_semis_5min` (39,756 bars), synthetic calendars.
- Configs `semis_1h.json`, `semis_5min.json`: pool 10, 200k steps (upstream default
  for pool 10), horizon 1 bar, test from 2026-01-01, seeds 0–4. Train is
  2024-11 to 2025-12. About 300 steps/s on 1h bars, so a seed takes minutes.
- **Mismatch with `semis-research` baselines:** there the last bar of each day is
  dropped so no target crosses the overnight gap; here AlphaGen's target does cross
  it on that bar. Baselines report Rank IC; AlphaGen prints IC and Rank IC.
- Baseline Rank IC to beat on test (from `semis-research/results/baselines.csv`):
  1h 1-bar reversal 1.77% (t=1.7); 5min 1-bar reversal 2.32% (t=8.1), but net
  Sharpe after costs is negative at every intraday size.

### 2026-11-20: S&P 500 scoreboard (AlphaGen finished 2026-11-22; 2012–2019 rerun 2026-11-23)

Same data, target (20-day return) and test period (2022-01-03 to 2026-09-30) for all.
Baselines use Alpha158 features, train 2012–2019, validation 2020–2021.

| Method | Test IC % mean (std) | Test Rank IC % mean (std) | Seeds | Notes |
| --- | --- | --- | --- | --- |
| LightGBM | 4.07 (0.10) | 1.52 (0.12) | 0,1,2 | Table 11 settings, 1000 rounds, no early stopping |
| XGBoost | 4.02 (0.14) | 1.60 (0.08) | 0,1,2 | same |
| MLP | 4.33 (1.02) | 1.52 (0.63) | 0,1,2 | best validation loss after epoch 1 in every seed |
| AlphaGen pool 100 | **7.07 (0.96)** | **2.05 (0.73)** | 0,1,2 (51,200 steps each) | lr 0.001, train 2012–2021. Per seed IC 6.00 / 7.87 / 7.33, Rank IC 1.28 / 2.73 / 2.15. Seed 0 resumed from 38,912 steps |
| AlphaGen pool 100, train 2012–2019 | **6.48 (1.16)** | 1.77 (0.62) | 0,1,2 (51,200 steps each) | Same as above but trained on the baselines' window; 2020–2021 unused. Per seed IC 5.30 / 7.62 / 6.54, Rank IC 1.06 / 2.13 / 2.12. Config `sp500_pool100_50k_train2019.json`, seeds run in parallel |

- AlphaGen trained on 2012–2019 only (same window as the baselines) keeps its IC
  lead: 6.48% vs 4.0–4.3%, every seed above. Rank IC 1.77% vs 1.5–1.6%, ahead on
  average only (seed 0 at 1.06% is below). Two extra training years added about
  0.6 points of IC, within one seed's spread.
- With early stopping on 2020–2021, LightGBM and XGBoost stopped after 4–5 trees
  (test IC 2.9% and 2.8%). Validation 2020–2021 (COVID) behaves unlike 2012–2019.
- AlphaGen budget cut to 50k steps per seed (PPO rounds up to 51,200). Seed 0 was
  started with `sp500_pool100.json` (200k) and stopped by hand at its 51,200-step
  checkpoint; seeds 1–2 use `sp500_pool100_50k.json`. Score seed 0 from
  `out/checkpoints/51200_steps_pool.json`. The 100k config was never run.
- AlphaGen cannot use the Mac GPU: it uses float64, which MPS does not support.
  On CPU it runs at about 85 steps per minute once the pool fills (~10 h per
  50k-step seed). The Mac slept for ~6 h overnight and paused training; runs now
  go under `caffeinate -is`.
- AlphaGen's test IC has been looked at during training, so the final numbers are
  not a clean held-out result. Tune any further changes on a validation period.

### 2026-11-20: S&P 500 dataset

- `data_scripts/fetch_sp500_yahoo.py` (yfinance 1.8.0, separate Python 3.12 env):
  today's 503 S&P 500 members, daily, 2011-01-03 to 2026-11-19, 0 missing.
- `data_scripts/dump_qlib.py` converts with upstream's `DumpDataAll` into
  `~/.qlib/qlib_data/us_sp500_1d`, instruments `sp500`.
- `tools/check_data.py`: 435–503 stocks with prices per day, no nulls. OK.
- Caveats: **survivorship bias** (current members only; removed companies are
  missing), vwap is the typical price (H+L+C)/3 because Yahoo has no VWAP, prices
  are split- and dividend-adjusted.
- `tools/diagnose_factors.py`, train 2012–2021, test 2022-01 to 2026-10, 20-day
  horizon: the random-factor noise band is ±0.15% (vs ±4.5% for the 10 semis).
  Low volatility (test IC -6.9%) and price level (-4.1%, t=-2.9) are measurable.
- Split used for training: train 2012-01-01 to 2021-12-31, test 2022-01-01 to
  2026-09-30 (upstream needs 30 trading days after the test end).

### 2026-11-20: Why the US semis runs (Nov 18–19) look bad

The 11 `semis_*` runs (AlphaGen on 10 US semiconductor stocks, 1-bar horizon) have
test IC between -3.9% and +2.9%, mean about -1%. Diagnosis
(`tools/diagnose_factors.py`, on `us_semis_1d_long`):

- **The test cannot tell a good factor from a random one.** A random-noise factor
  scores a test IC within ±4.5% in 95% of draws (10 stocks, ~220 test days). Every
  run lands inside that band. The paper uses 300–500 stocks per day.
- **Textbook factors are also inside the noise band** (20/60-day momentum, 5-day
  reversal, low volatility: test |IC| at most 4.7%, t below 1.5).
- **Training rewards stock identity.** The strongest in-sample signal is the raw
  price level (train IC -12.9% at 20 days, t=-4.3), and it vanishes in test. The
  RL pools are full of price-level formulas (`Max($open,10d)`, `Div(-10,$open)`),
  so the agent memorizes which of the 10 stocks rose in training.
- **Severe overfitting.** Train ensemble IC 18.3% vs test 0.45% (semis_1d s0).
- Prices are split-adjusted (checked NVDA 2021 and 2024, AVGO 2024), so that is
  not the cause.

Conclusion: tuning the RL (steps, learning rate, pool size) cannot fix this. The
universe has to be much wider, and the horizon should match the paper (20 days).

### 2026-11-08: Baostock fetch for the tiny window (blocked)

- Command: `fetch_baostock_index.py --start 2019-01-01 --end 2022-07-01 --workers 6`
- Membership: 455 unique CSI300 stocks over 2019-01 to 2022-07 (8 sample dates).
- 25 of 455 stocks downloaded, then every request returned error 10001011,
  `黑名单用户，请与管理员联系` ("blacklisted user, contact the administrator").
- Likely cause: upstream's `_query_as_data_frame` retries 20 times per query, and
  my script retried that up to 6 times across 6 workers, so failures caused bursts
  of requests. The script now stops at the first block, uses 2 workers, and allows
  2 upstream retries.
- The 25 finished stocks are kept in `data/baostock/k_data/`.
- Earlier, on 2026-11-06, Baostock also hung without a timeout and reset
  connections several times, so it is unreliable as a bulk source from here.
