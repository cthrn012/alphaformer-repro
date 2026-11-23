Hi Yuzhou,

Quick update on the AlphaGen / AlphaFormer reproduction and the semis question.

**1. AlphaGen reproduces on S&P 500 (daily, 20-day return target)**

Test 2022-01 to 2026-09 for all. The ML baselines train on 2012–2019 (the MLP picks
its epoch on 2020–2021); AlphaGen trains on 2012–2021 with no validation set, so it
sees two more years of data. Mean (std) over 3 seeds.

| Method | Test IC % | Test Rank IC % |
|---|---|---|
| LightGBM | 4.07 (0.10) | 1.52 (0.12) |
| XGBoost | 4.02 (0.14) | 1.60 (0.08) |
| MLP | 4.33 (1.02) | 1.52 (0.63) |
| AlphaGen, pool 100 | **7.07 (0.96)** | **2.05 (0.73)** |

AlphaGen beats the ML baselines on IC in every seed; on Rank IC only on average
(seed 0 is below them). Caveats: current S&P 500 members only (survivorship bias),
50k steps per seed rather than the paper's budget, and seed 0 was resumed from a
checkpoint.

**2. Semis intraday (NVDA AMD AVGO INTC QCOM TXN MU AMAT LRCX KLAC)**

Alpaca bars, train 2024-11 to 2025-12, test from 2026-01-01. Pool of 10 factors,
200k steps, 5 seeds. Scored like my reversal baseline: rank IC with no overnight
target, long-short top 3 / bottom 3, costs in bp per unit of turnover.

| Setup | Rank IC % (t; AlphaGen: mean per-seed t) | Gross Sharpe | Net Sharpe @ 0.5 / 1 / 2 bp | Break-even cost (bp) |
|---|---|---|---|---|
| 1h bars, 1-bar target: AlphaGen | 0.10 (noise) | – | – | – |
| 1h bars: 1-bar reversal | 1.77 (1.7) | – | – | – |
| 5min bars, 1-bar target: AlphaGen | 3.49 (≈12.6) | 7.1 | −2.3 / −11.8 / −30.6 | 0.38 |
| 5min bars: 1-bar reversal | 2.32 (8.1) | 3.1 | −6.3 / −15.6 / −34.3 | 0.16 |
| 5min bars, 12-bar (1h) target: AlphaGen | 1.51 (≈1.8), range 0.23–2.25 | 1.9 | 1.2 / 0.6 / −0.7 | 1.48 (0.74–2.01) |
| 5min bars: 12-bar reversal | 1.25 (1.3) | 1.7 | 0.9 / 0.1 / −1.4 | 1.08 |

On 5-minute bars AlphaGen finds a real signal that beats reversal before costs (all
5 seeds, Rank IC 3.43–3.59%), but with a next-bar target it trades about 2.7× the book
every bar and only breaks even at about 0.4 bp, so it is not tradable after realistic
costs. On 1-hour bars it finds nothing. Training on a 1-hour target and rebalancing
every 12 bars raises the break-even cost to about 1.5 bp and keeps net Sharpe positive
up to 1 bp, but the signal gets much weaker (t ≈ 2 per seed, one seed near zero) and
it still loses at 2 bp. The test period is about 10.5 months, so Sharpe differences of
a few tenths between rows are within noise.

Next I'm planning to add a trading-cost penalty to AlphaGen's training reward, so
it is scored on IC net of the turnover its factors would cause rather than on IC
alone, and see whether that finds signals that survive 2 bp on the 5-minute bars.

Also, would it be possible to get access to the lab server? Each AlphaGen run takes
about an hour and a half on my laptop, and the cost-penalty experiments will need
several more rounds of 5 seeds, so it would help a lot to run them there. A few CPU
cores and a few GB of disk would be plenty, and I'm happy to follow whatever usage
rules you have. I can send my SSH public key if that helps. And could you add me to
the Overleaf project as well? I'd like to start writing up the setup and these
results there.

Happy to go through it Thursday.

Catherine
