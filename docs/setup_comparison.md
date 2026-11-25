# Experimental setups in the papers Yuzhou sent, vs ours

Papers (read from the PDFs, Nov 25 2026):

- **FinD3**: Mei et al., CIKM 2025 (ECNU). Dual 3D state-space model plus dynamic hypergraph.
- **DCSA**: "Dynamic Cross-Market Systematic Attention for Stock Prediction", ICLR 2027 submission. A plug-in that improves DTML, MASTER and FinD3.
- **Hermes**: Qiu et al., NeurIPS 2026 (ECNU). Multi-scale spatial-temporal hypergraph.
- **Ada-MSHyper**: Shang et al., NeurIPS 2024. A general forecasting model, not a stock paper. Hermes borrows the multi-scale hypergraph idea, not its setup.

## Side by side

| | FinD3 (CIKM'25) | Hermes (NeurIPS'26) | DCSA (ICLR'27 sub.) | Ours: S&P 500 | Ours: semis |
|---|---|---|---|---|---|
| Market / universe | NASDAQ 1,026, NYSE 1,737 (RSR dataset, Feng et al. 2019) | NASDAQ, NYSE (same RSR data) + S&P 500 (474 stocks, Huynh et al. 2023) | CN800, US500, HK800: top 800/500/800 by daily trading amount, delisted stocks included | Current S&P 500 members (survivorship bias) | 10 US semis |
| Data source | Google Finance (public) | Public datasets | CRSP + CSMAR (licensed, not redistributable) | Qlib / Yahoo | Alpaca |
| Frequency | Daily | Daily | Daily | Daily | 5-min, 1-hour |
| Train / valid / test | 2013–2015 / 2016 / 2017 (756/252/237 days) | NASDAQ/NYSE: 756/252/273 days, 2013-01 to 2017-12. S&P: 1006/253/352 days, 2016-01 to 2022-05 | 2015–2022 / 2023 / 2024–2025 | Baselines: 2012–2019, MLP epoch picked on 2020–21. AlphaGen: 2012–2021 (rerun: 2012–2019). Test 2022-01 to 2026-09 | 2024-11 to 2025-12 / none / 2026 |
| Split type | Fixed, chronological | Fixed, chronological | Fixed, chronological | Fixed | Fixed |
| Features | 5, 10, 20, 30-day moving averages + close | Same 5 indicators | Alpha158 | AlphaGen: OHLCV + vwap. Baselines: Alpha158 | OHLCV + vwap; Alpha158 for LightGBM |
| Lookback | Grid {24…144} days | 16 days | Not stated in main text | AlphaGen up to 100 days | Up to 100 bars |
| Label | Next-day return | Next-day return | Next-day return (CN: day t+2, because of T+1 settlement) | **20-day return** | 1 or 12 bars ahead |
| Prediction metrics | None (portfolio only) | IC, "RIC" (see note 2) | IC, ICIR, RankIC, RankICIR | IC, Rank IC | Rank IC (+ t) |
| Portfolio | Top-K long-only, 1-day hold, cumulative return (IRR) + Sharpe | Top-5 long-only, Sharpe | Hold 50 stocks, each day swap the worst 5 for the best 5 (Qlib TopkDropout). AR + Sharpe | None yet | Long top 3 / short bottom 3 |
| Costs | None | None ("before transaction costs") | Yes: US 0.00206% SEC fee; CN 0.15% buy / 0.25% sell; HK 0.01085% | None | 0.5 / 1 / 2 bp per unit turnover |
| Runs / reporting | 1 fixed seed (2025) | No error bars ("[N/A]" in checklist) | 5 runs, mean ± std, t-test p = 0.05 | 3 seeds, mean (std) | 5 seeds |
| Baselines | ARIMA, Adv-ALSTM, HATS, HMG-TF, HATR, DQN, iRDPG, RAT, SFM, DA-RNN, PatchTST, DLinear, iTransformer, RSR-I, STHAN-SR, ALSP-TF, CI-STHPAN | ESTIMATE, STHAN-SR, Ada-MSHyper, iTransformer, PatchTST, DUET, StockMixer, DLinear, TimeMixer, RSR-I, GAT, RGCN, ALSTM, LSTM | DTML, MASTER, FinD3 (+ MCI-GRU, FactorGCL) | LightGBM, XGBoost, MLP | Reversal, LightGBM |
| Formulaic alpha / AlphaGen? | No | No | No | Yes | Yes |

## Headline numbers (for scale only; labels differ from ours)

- **FinD3** (NASDAQ / NYSE, 2017): Sharpe 2.32 / 2.23, cumulative return 1.03 / 0.89. The best baseline, CI-STHPAN, gets 2.01 / 2.14.
- **Hermes**:

  | Dataset | IC | Sharpe |
  |---|---|---|
  | NASDAQ | 0.044 | 2.16 |
  | NYSE | 0.032 | 1.66 |
  | S&P 500 | 0.050 | 2.25 |

- **DCSA, US500, 2024–2025, next-day returns**:

  | Model | IC | RankIC | Sharpe |
  |---|---|---|---|
  | DTML | 0.056 | 0.030 | 1.0 |
  | MASTER | 0.072 | 0.030 | 1.1 |
  | FinD3 | 0.035 | 0.029 | 0.8 |
  | With DCSA added | 0.068–0.087 | 0.033–0.041 | 1.3–1.6 |

- **Ours**: AlphaGen on S&P 500 reaches IC 6.48% (trained 2012–2019) on a *20-day* target. That is **not comparable** to the next-day numbers above until we switch the label.

## Notes and caveats

1. Two benchmark families:
   - **RSR NASDAQ/NYSE 2013–2017** (FinD3, Hermes): public, old, long-only, no costs.
   - **Liquidity-ranked universes with Alpha158** (DCSA): IC/ICIR/RankIC/RankICIR, a TopK-dropout portfolio with costs, and 5 seeds with t-tests.
2. Hermes's "RIC" values (0.33–0.54) are far too large for a rank IC. Their ablation table labels the same column "ICIR", so it is probably ICIR. Don't quote it as Rank IC.
3. DCSA uses CRSP with delisted stocks, which avoids the survivorship bias we have. UCR may have CRSP through WRDS. Worth asking.
4. None of the papers do intraday data or treat costs as more than a tiny fee. Our cost-aware semis result has no direct competitor here. That's good for novelty, but we have to justify the setup ourselves.

## Proposed alignment (to discuss with Yuzhou)

1. **Main S&P table in DCSA's protocol:**
   - US top-500 by dollar volume (with delisted stocks if CRSP is available).
   - Alpha158 for the ML baselines.
   - Train 2015–2022, valid 2023, test 2024–2025.
   - Next-day return label.
   - Report IC, ICIR, RankIC and RankICIR, plus AR and Sharpe from TopkDropout (50, drop 5) with costs.
   - 5 seeds, mean ± std, t-tests.
   - Add MASTER (public code) and FinD3 (public code) as baselines next to LightGBM, XGBoost and MLP.
2. **Optionally**, run AlphaGen on the public RSR NASDAQ/NYSE data (2013–2017) and report top-5 Sharpe and IRR. That makes it directly comparable with the FinD3 and Hermes tables.
3. **Keep the semis intraday study** as the cost-aware extension. Report it with the same metric names (IC, ICIR, RankIC, RankICIR, Sharpe), and keep net-of-cost Sharpe and break-even cost as the added contribution.

Code changes needed:

- AlphaGen: a 1-day label option for the S&P run. rl_semis.py already has `--horizon`; the S&P config uses upstream rl.py's 20-day target.
- Scorer: ICIR/RankICIR and the TopkDropout backtest.
- A new data pull for 2015–2025.
