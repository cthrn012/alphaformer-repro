#!/usr/bin/env python3
"""Evaluation protocol of the DCSA paper (ICLR 2027 submission), for daily signals.

Used by tools/ml_baselines.py --dcsa and tools/score_sp500.py. Given a score per
(day, stock) made with data up to that day's close, it reports:

- IC, ICIR, RankIC, RankICIR against the next-day return close[t+1] / close[t] - 1.
  IC and RankIC are means of the daily cross-sectional Pearson / Spearman
  correlations; ICIR and RankICIR are those means divided by the daily std
  (not annualized), as in DCSA Appendix D and Qlib.
- A TopkDropout portfolio (DCSA: hold 50 stocks; each day sell the 5 held stocks
  ranked lowest and buy the 5 best-ranked stocks not held), following Qlib's
  TopkDropoutStrategy selection rule. Equal weights, rebalanced daily. Annualized
  return AR = 252 * mean daily return and Sharpe SR = sqrt(252) * mean / std, with
  a zero risk-free rate. Costs are charged per side on the traded fraction of
  the book: DCSA's US cost (the 0.00206% SEC fee) and a more realistic 5 bp.
"""
import numpy as np
import pandas as pd

TOPK, N_DROP = 50, 5
SEC_FEE = 0.0000206    # DCSA's US trading cost, per side here
REALISTIC = 0.0005     # 5 bp per side
SUMMARY = ["ic", "icir", "rank_ic", "rank_icir", "ar", "sr", "ar_5bp", "sr_5bp",
           "mdd", "turnover"]


def load_returns(index, start, end):
    """Next-day returns (datetime x instrument); Qlib must be initialised."""
    from qlib.data import D
    frame = D.features(D.instruments(index), ["Ref($close, -1) / $close - 1"], start, end)
    return frame.iloc[:, 0].unstack("instrument").sort_index()


def wide(pred, ret):
    if isinstance(pred, pd.Series):
        pred = pred.unstack("instrument")
    return pred.reindex(index=ret.index, columns=ret.columns)


def daily_corr(score, ret, method):
    def one(day):
        s, r = score.loc[day], ret.loc[day]
        ok = s.notna() & r.notna()
        return s[ok].corr(r[ok], method=method) if ok.sum() >= 3 else np.nan
    return pd.Series([one(d) for d in score.index], index=score.index).dropna()


def topk_dropout(score, ret, topk=TOPK, n_drop=N_DROP):
    """Daily equal-weight returns and traded fraction of the book (per side)."""
    held, gross, traded = [], [], []
    for day in score.index:
        s = score.loc[day].dropna().sort_values(ascending=False)
        if s.empty:
            gross.append(np.nan)
            traded.append(0.0)
            continue
        rank = s.reindex(held).fillna(-np.inf).sort_values(ascending=False)  # held, best first
        last = list(rank.index)
        today = [c for c in s.index if c not in set(last)][:n_drop + topk - len(last)]
        comb = pd.concat([rank, s.reindex(today)]).sort_values(ascending=False)
        sell = [c for c in last if c in set(comb.index[-n_drop:])] if last else []
        buy = today[:len(sell) + topk - len(last)]
        held = [c for c in last if c not in set(sell)] + buy
        traded.append(len(sell) / topk if last else 0.0)   # opening the book is not churn
        gross.append(ret.loc[day].reindex(held).fillna(0.0).mean())
    return pd.Series(gross, index=score.index).dropna(), pd.Series(traded, index=score.index)


def evaluate(pred, ret):
    score = wide(pred, ret)
    ic = daily_corr(score, ret, "pearson")
    rank_ic = daily_corr(score, ret, "spearman")
    gross, traded = topk_dropout(score, ret)
    traded = traded.reindex(gross.index)
    row = {"ic": ic.mean(), "icir": ic.mean() / ic.std(),
           "rank_ic": rank_ic.mean(), "rank_icir": rank_ic.mean() / rank_ic.std(),
           "turnover": traded.mean(), "n_days": int(ic.size)}
    for tag, cost in (("", SEC_FEE), ("_5bp", REALISTIC)):
        net = gross - 2 * cost * traded          # sell and buy the same fraction
        row[f"ar{tag}"] = 252 * net.mean()
        row[f"sr{tag}"] = np.sqrt(252) * net.mean() / net.std()
        if not tag:
            wealth = (1 + net).cumprod()
            row["mdd"] = (wealth / wealth.cummax() - 1).min()
    return row


def describe(row):
    return (f"IC {row['ic']:.4f} ICIR {row['icir']:.3f} RankIC {row['rank_ic']:.4f} "
            f"RankICIR {row['rank_icir']:.3f} | AR {row['ar']:.3f} SR {row['sr']:.2f} "
            f"(5 bp: AR {row['ar_5bp']:.3f} SR {row['sr_5bp']:.2f}) MDD {row['mdd']:.3f} "
            f"turnover {row['turnover']:.3f}")
