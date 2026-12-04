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
Stress periods are shaded. Writes results/figures/structure_over_time.{pdf,png}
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

ROOT = Path(__file__).resolve().parent.parent
STRESS = [("2020-02-19", "2020-04-07", "COVID crash"), ("2022-01-03", "2022-10-12", "2022 bear market")]
INK, MUTED, LINE, BAND = "#1f2933", "#6b7280", "#2563eb", "#e5e7eb"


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

    plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.edgecolor": MUTED,
                         "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED})
    fig, axes = plt.subplots(3, 1, figsize=(6.75, 4.2), sharex=True,
                             gridspec_kw=dict(height_ratios=[1, 1, 1], hspace=0.12))
    roll = 20
    axes[0].plot(s.index, s["index"], color=LINE, lw=1.2)
    axes[0].set_yscale("log")
    axes[0].set_ylabel("Equal-weight\nS&P 500 (log)")
    axes[1].plot(s.index, s.stocks_covered.rolling(roll, min_periods=1).mean(), color=LINE, lw=1.2)
    axes[1].set_ylabel("Stocks in\npersistent groups")
    axes[1].set_ylim(bottom=0)
    axes[2].plot(s.index, s.purity.rolling(roll, min_periods=1).mean(), color=LINE, lw=1.2)
    axes[2].plot(s.index, s.purity_random.rolling(roll, min_periods=1).mean(), color=MUTED, lw=1.0, ls="--")
    axes[2].set_ylabel("Sector purity")
    axes[2].set_ylim(0, 1)
    last = s.index[-1]
    axes[2].annotate("zigzag groups", (last, s.purity.rolling(roll).mean().iloc[-1]), xytext=(4, 0),
                     textcoords="offset points", va="center", color=INK, fontsize=7)
    axes[2].annotate("random groups", (last, s.purity_random.rolling(roll).mean().iloc[-1]), xytext=(4, 0),
                     textcoords="offset points", va="center", color=MUTED, fontsize=7)
    for ax in axes:
        ax.grid(axis="y", color=BAND, lw=0.6)
        ax.spines[["top", "right"]].set_visible(False)
        for start, end, _ in STRESS:
            ax.axvspan(pd.Timestamp(start), pd.Timestamp(end), color=BAND, lw=0, zorder=0)
    for start, end, label in STRESS:
        align = "right" if label.startswith("COVID") else "left"
        x = pd.Timestamp(end if align == "left" else start)
        pad = pd.Timedelta(days=20) * (1 if align == "left" else -1)
        axes[0].text(x + pad, 0.08, label, transform=axes[0].get_xaxis_transform(), ha=align,
                     va="bottom", fontsize=7, color=INK)
    for ax, tag in zip(axes, "abc"):
        ax.text(-0.16, 1.0, f"({tag})", transform=ax.transAxes, fontsize=8, va="top", color=INK)
    axes[2].xaxis.set_major_locator(mdates.YearLocator(2))
    axes[2].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    axes[2].set_xlim(s.index[0], s.index[-1])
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
