#!/usr/bin/env python3
"""Check the RSR NASDAQ/NYSE data (Feng et al. 2019) for look-ahead in its price scaling.

    .venv/bin/python tools/rsr_leak_check.py

RSR divides every price by the maximum close over 2013-2017, test year included
(preprocess/eod.py). This prints how many stocks reach exactly 1, how many peak in the
test year, and the test-period rank IC and top-5 portfolio of a trivial signal a model
can compute from its own 120-day window: headroom = 1 - (highest scaled close in the
window), on RSR scaling and on leak-free scaling (each stock divided by its training max).
"""
from scipy.stats import spearmanr
base = "data/rsr/data"
def run(market, valid_index, test_index, trade_dates):
    tickers = np.genfromtxt(f"{base}/{market}_tickers_qualify_dr-0.98_min-5_smooth.csv", dtype=str)
    P = []
    for t in tickers:
        a = np.loadtxt(f"{base}/2013-01-01/{market}_{t}_1.csv", delimiter=",")[:, 5]
        P.append(a[:trade_dates])
    P = np.array(P); P[np.abs(P + 1234) < 1e-8] = np.nan          # stocks x days
    print(f"\n== {market}: {len(tickers)} stocks, days {P.shape[1]}")
    full_max = np.nanmax(P, axis=1)
    print(f"max scaled close over ALL days: median {np.nanmedian(full_max):.4f}, share ==1: {(np.abs(full_max-1)<1e-6).mean():.3f}")
    argmax = np.nanargmax(P, axis=1)
    print(f"share of stocks whose all-period max falls in the test year: {(argmax >= test_index).mean():.3f}")
    train_max = np.nanmax(P[:, :valid_index], axis=1)
    leakfree = P / train_max[:, None]                            # what scaling by train max gives
    ret = P[:, 1:] / P[:, :-1] - 1                               # ret[:, t-1] = return day t-1 -> t
    def evaluate(X, name):
        ics, top5 = [], []
        for t in range(test_index, trade_dates):                 # predict day t from inputs up to t-1
            win = X[:, max(0, t - 120):t]
            s = 1 - np.nanmax(win, axis=1)                       # headroom within the 120-day window
            r = ret[:, t - 1]
            ok = ~np.isnan(s) & ~np.isnan(r)
            if ok.sum() < 10: continue
            ics.append(spearmanr(s[ok], r[ok])[0])
            idx = np.where(ok)[0][np.argsort(-s[ok])[:5]]
            top5.append(r[idx].mean())
        ics, top5 = np.array(ics), np.array(top5)
        print(f"  {name:34s} rank IC {ics.mean():+.4f} (t {ics.mean()/ics.std()*np.sqrt(len(ics)):+.1f})  "
              f"top-5 cum. return {np.prod(1+top5)-1:+.2f}  Sharpe {top5.mean()/top5.std()*15.87:+.2f}")
    evaluate(P, "RSR scaling (max incl. test year)")
    evaluate(leakfree, "leak-free scaling (train max)")
    m = np.nanmean(ret[:, test_index-1:trade_dates-1], axis=0)
    print(f"  {'equal-weight market':34s} cum. return {np.prod(1+m)-1:+.2f}  Sharpe {m.mean()/m.std()*15.87:+.2f}")
run("NASDAQ", 756, 1008, 1245)
run("NYSE", 756, 1008, 1245)
