#!/usr/bin/env python3
"""Figure: persistent market structure over time (S&P 500), a Figure 1 candidate.

    python tools/figure_structure.py            (needs matplotlib, pandas, pyarrow)

Reads data/topology/sp500_zigzag.pkl (tools/topology_hypergraphs.py), the S&P 500
returns (data/sp500_returns.parquet) and GICS sectors (data/sp500_yahoo/gics.csv).
Three stacked panels on one time axis:
  (a) equal-weight S&P 500 index (log scale),
  (b) number of stocks in zigzag hyperedges (groups linked in 5+ consecutive patches),
  (c) sector purity: mean share of a hyperedge's largest GICS sector, against the
      same statistic for random groups of the same sizes.
The COVID drawdown and the drop in (b) are circled. Writes results/figures/structure_over_time.{pdf,png}
and the daily series to results/structure_over_time.csv.
"""
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import matplotlib.ticker as ticker
from matplotlib.patches import Ellipse

ROOT = Path(__file__).resolve().parent.parent
RED, GREEN, NAVY = "#b5514f", "#6a9a58", "#1f2f8a"


def series(rng):
    with open(ROOT / "data" / "topology" / "sp500_zigzag.pkl", "rb") as f:
        topo = pickle.load(f)
    gics = pd.read_csv(ROOT / "data" / "sp500_yahoo" / "gics.csv")
    sector = dict(zip(gics.Symbol.str.replace(".", "-", regex=False), gics["GICS Sector"]))
    sector.update(zip(gics.Symbol, gics["GICS Sector"]))
    pool = np.array([sector[t] for t in sector])
    rows = []
    for day, groups in zip(topo["days"], topo["groups"]):
        labelled = [[sector[t] for t in g if t in sector] for g in groups]
        labelled = [g for g in labelled if len(g) >= 3]
        if labelled:
            pur = np.mean([pd.Series(g).value_counts().iloc[0] / len(g) for g in labelled])
            rand = np.mean([pd.Series(rng.choice(pool, len(g), replace=False)).value_counts().iloc[0] / len(g)
                            for g in labelled])
        else:
            pur = rand = np.nan
        sizes = [len(g) for g in groups]
        rows.append(dict(day=pd.Timestamp(day), hyperedges=len(groups),
                         stocks_covered=sum(sizes), purity=pur, purity_random=rand))
    return pd.DataFrame(rows).set_index("day")


def main():
    rng = np.random.default_rng(0)
    s = series(rng)
    ret = pd.read_parquet(ROOT / "data" / "sp500_returns.parquet")
    index = (1 + ret.mean(axis=1).fillna(0)).cumprod()
    index = index[index.index >= s.index[0]]
    s["index"] = index.reindex(s.index)
    out = ROOT / "results" / "structure_over_time.csv"
    s.to_csv(out)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.linewidth": 0.8,
                         "xtick.major.width": 0.8, "ytick.major.width": 0.8})
    fig, axes = plt.subplots(3, 1, figsize=(7.0, 5.2), sharex=True, gridspec_kw=dict(hspace=0.45))
    roll = 20
    covered = s.stocks_covered.rolling(roll, min_periods=1).mean()
    purity = s.purity.rolling(roll, min_periods=1).mean()
    purity_random = s.purity_random.rolling(roll, min_periods=1).mean()

    axes[0].plot(s.index, s["index"], color=NAVY, lw=1.0, ls="--")
    axes[0].set_yscale("log")
    axes[0].yaxis.set_major_locator(ticker.FixedLocator([1, 2, 5, 10]))
    axes[0].yaxis.set_major_formatter(ticker.FormatStrFormatter("%g"))
    axes[0].yaxis.set_minor_locator(ticker.NullLocator())
    axes[1].plot(s.index, covered, color=RED, lw=1.4)
    axes[1].set_ylim(0, 420)
    axes[2].plot(s.index, purity, color=RED, lw=1.4, label="Zigzag groups")
    axes[2].plot(s.index, purity_random, color=GREEN, lw=1.4, label="Random groups of the same sizes")
    axes[2].set_ylim(0, 1.05)
    axes[2].legend(loc="lower left", ncol=2, frameon=False, fontsize=7, handlelength=2)
    titles = ["(a) Equal-weight S&P 500 (log scale)", "(b) Stocks in persistent groups (zigzag hyperedges)",
              "(c) Share of each group from its largest GICS sector"]
    for ax, title in zip(axes, titles):
        ax.set_title(title, loc="left", fontsize=9, fontweight="bold", pad=4)
        ax.grid(axis="y", color="#e6e6e6", lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)

    # hand-style annotations: circle the COVID drawdown and the drop in persistent structure
    crash = mdates.date2num(pd.Timestamp("2020-03-23"))
    low = s["index"].loc["2020-02-01":"2020-05-01"].min()
    axes[0].add_patch(Ellipse((crash, low * 1.3), 300, low * 1.1, transform=axes[0].transData,
                              fill=False, lw=1.1, color="black"))
    axes[0].text(mdates.date2num(pd.Timestamp("2017-06-01")), 7.5, "COVID crash", fontsize=8,
                 ha="center", fontweight="bold")
    axes[0].annotate("", xy=(crash - 150, low * 1.55), xytext=(mdates.date2num(pd.Timestamp("2018-04-01")), 7.0),
                     arrowprops=dict(arrowstyle="-|>", color="#9bbbd8", lw=1.6))
    dip = mdates.date2num(pd.Timestamp("2020-05-15"))
    axes[1].add_patch(Ellipse((dip, 208), 330, 70, fill=False, lw=1.1, color="black"))
    axes[1].annotate("persistent groups shrink:\n248 stocks before the crash,\n~203 two months later",
                     xy=(dip + 120, 180), xytext=(mdates.date2num(pd.Timestamp("2021-10-01")), 40),
                     fontsize=7.5, ha="left", va="bottom",
                     arrowprops=dict(arrowstyle="-|>", color="#9bbbd8", lw=1.6))
    axes[2].text(mdates.date2num(pd.Timestamp("2012-01-01")), 0.585,
                 "groups found from returns alone are ~80% one sector (random groups: 37%)",
                 fontsize=7.5, va="center")

    axes[2].xaxis.set_major_locator(mdates.YearLocator(2))
    axes[2].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axes[2].set_xlim(s.index[0], s.index[-1])
    axes[2].set_xlabel("Date")
    fig_dir = ROOT / "results" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(fig_dir / f"structure_over_time.{ext}", bbox_inches="tight", dpi=200)
    print(f"wrote {fig_dir}/structure_over_time.pdf/.png and {out}")

    covid = s.loc["2020-02-19":"2020-04-07"]
    before = s.loc["2019-09-01":"2020-02-18"]
    after = s.loc["2020-04-08":"2020-06-30"]
    print(f"stocks in groups: before COVID {before.stocks_covered.mean():.0f}, during {covid.stocks_covered.mean():.0f}, "
          f"Apr-Jun {after.stocks_covered.mean():.0f}; hyperedges/day {before.hyperedges.mean():.1f} -> "
          f"{covid.hyperedges.mean():.1f}")
    print(f"purity: before {before.purity.mean():.2f}, during {covid.purity.mean():.2f}; "
          f"random {s.purity_random.mean():.2f}; overall {s.purity.mean():.2f}")
    by_year = s.groupby(s.index.year)[["hyperedges", "stocks_covered", "purity"]].mean().round(2)
    print(by_year.to_string())


if __name__ == "__main__":
    main()
