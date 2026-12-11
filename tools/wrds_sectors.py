#!/usr/bin/env python3
"""Point-in-time sector universes from WRDS (CRSP + Compustat), free of survivorship bias.

    pip install wrds pandas pyarrow
    python tools/wrds_sectors.py                 # asks for your WRDS username and password
    python tools/wrds_sectors.py --asof 2020-12-31 --size 20 --start 2019-01-01 --end 2025-12-31

Every choice uses only what was known on --asof (default 2020-12-31, the day before training
starts), so the universes do not depend on which companies later survived:

- members: stocks in the S&P 500 on --asof (crsp.dsp500list);
- sector: each company's GICS code on --asof (comp.co_hgic, historical GICS; linked to CRSP
  through crsp.ccmxpf_lnkhist), not today's code;
      SEMI  GICS industry 453010 (semiconductors and semiconductor equipment)
      SOFT  GICS industry 451030 (software)
      HARD  GICS industry group 4520 (technology hardware and equipment)
      UTIL  GICS sector 55 (utilities)
- size: the --size largest by market value on --asof (one share class per company);
- ticker: the ticker on --asof (crsp.dsenames), so e.g. META appears as FB.

Daily total returns (dividends included) for --start..--end come from crsp.dsf_v2 (CRSP's
current format; the legacy crsp.dsf stops at 2024). When a stock is delisted (acquired,
dropped, bankrupt) its series ends; the delisting return from crsp.dsedelist is added on
the delisting day when CRSP has one. The stock then counts as missing (FinD3 masks it), which is
exactly what removes survivorship bias: those stocks are in the universe while they traded.

Writes data/crsp/members_<asof>.csv (one row per stock) and data/crsp/returns_<asof>.parquet
(date x ticker daily returns). Then, in the repo:
    .venv/bin/python tools/find3_prep_sp500.py --sectors --source crsp
    python tools/topology_hypergraphs.py --market SEMI --source crsp --residual mean --k 2 [--sliding 5]
Your WRDS login is only typed into the wrds package's own prompt; it is not stored by this
script (the wrds package may offer to save a ~/.pgpass file; that is its choice to ask).
"""
import argparse
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

RULES = {   # sector -> (Compustat historical GICS column, code)
    "SEMI": ("gind", "453010"),
    "SOFT": ("gind", "451030"),
    "HARD": ("ggroup", "4520"),
    "UTIL": ("gsector", "55"),
}


def query(db, sql, params, what):
    try:
        return db.raw_sql(sql, params=params)
    except Exception as err:   # name the table so a renamed WRDS column is quick to fix
        raise SystemExit(f"WRDS query for {what} failed: {err}\nCheck your subscription and the "
                         f"table's columns, e.g. db.describe_table('crsp', 'dsf_v2').") from err


def members_on(db, asof, size):
    sql = """
        with sp as (
            select permno from crsp.dsp500list
            where start <= %(asof)s and ending >= %(asof)s),
        link as (
            select l.lpermno as permno, l.gvkey from crsp.ccmxpf_lnkhist l
            where l.linktype in ('LU', 'LC') and l.linkprim in ('P', 'C')
              and l.linkdt <= %(asof)s and coalesce(l.linkenddt, '9999-12-31') >= %(asof)s),
        gics as (
            select gvkey, gsector, ggroup, gind, gsubind from comp.co_hgic
            where indfrom <= %(asof)s and coalesce(indthru, '9999-12-31') >= %(asof)s),
        names as (
            select permno, ticker, comnam from crsp.dsenames
            where namedt <= %(asof)s and nameendt >= %(asof)s),
        cap as (   -- market value on the last trading day up to asof (thousands of dollars)
            select distinct on (permno) permno, date as cap_date, abs(prc) * shrout as mcap
            from crsp.dsf
            where date <= %(asof)s and date > %(asof)s::date - 10 and prc is not null
            order by permno, date desc)
        select sp.permno, link.gvkey, names.ticker, names.comnam, gics.gsector, gics.ggroup,
               gics.gind, gics.gsubind, cap.mcap, cap.cap_date
        from sp join link using (permno) join gics using (gvkey)
             left join names using (permno) left join cap using (permno)
    """
    df = query(db, sql, {"asof": asof}, "S&P 500 members with GICS and market value")
    for col in ("gsector", "ggroup", "gind", "gsubind"):
        df[col] = df[col].astype(str).str.replace(r"\.0$", "", regex=True)
    df["permno"] = df["permno"].astype(int)
    rows = []
    for sector, (col, code) in RULES.items():
        part = df[df[col] == code].sort_values("mcap", ascending=False)
        part = part.drop_duplicates("gvkey").head(size)   # one share class per company
        rows.append(part.assign(sector=sector))
    out = pd.concat(rows, ignore_index=True)
    dup = out["ticker"].duplicated(keep=False) | out["ticker"].isna()
    out.loc[dup, "ticker"] = out.loc[dup, "ticker"].fillna("P") + "_" + out.loc[dup, "permno"].astype(str)
    return out


def daily_returns(db, permnos, start, end):
    params = {"permnos": tuple(int(p) for p in permnos), "start": start, "end": end}
    ret = query(db, """
        select permno, dlycaldt as date, dlyret as ret from crsp.dsf_v2
        where permno in %(permnos)s and dlycaldt between %(start)s and %(end)s""",
                params, "daily returns (crsp.dsf_v2)")
    dl = query(db, """
        select permno, dlstdt as date, dlret as ret from crsp.dsedelist
        where permno in %(permnos)s and dlstdt between %(start)s and %(end)s and dlret is not null""",
               params, "delisting returns (crsp.dsedelist)")
    ret["date"], dl["date"] = pd.to_datetime(ret["date"]), pd.to_datetime(dl["date"])
    ret = ret.dropna(subset=["ret"])
    have = set(zip(ret["permno"], ret["date"]))
    dl = dl[[(p, d) not in have for p, d in zip(dl["permno"], dl["date"])]]
    return pd.concat([ret, dl], ignore_index=True), len(dl)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--asof", default="2020-12-31", help="universes chosen with data up to this day")
    parser.add_argument("--size", type=int, default=20, help="largest stocks per sector")
    parser.add_argument("--start", default="2019-01-01", help="first return day (history for the "
                        "moving averages and the topology look-back before training starts)")
    parser.add_argument("--end", default="2025-12-31")
    parser.add_argument("--out", default=str(ROOT / "data" / "crsp"))
    parser.add_argument("--username", default=None, help="WRDS username (asked if omitted)")
    args = parser.parse_args()

    import wrds   # pip install wrds
    db = wrds.Connection(wrds_username=args.username) if args.username else wrds.Connection()
    members = members_on(db, args.asof, args.size)
    long, added = daily_returns(db, members["permno"], args.start, args.end)
    db.close()

    tick = dict(zip(members["permno"], members["ticker"]))
    wide = long.assign(ticker=long["permno"].map(tick)).pivot_table(
        index="date", columns="ticker", values="ret", aggfunc="first").sort_index()
    last = wide.apply(lambda s: s.last_valid_index())
    members["last_day"] = members["ticker"].map(lambda t: str(last[t].date()) if t in last and pd.notna(last[t]) else "")
    end = pd.Timestamp(args.end) - pd.Timedelta(days=7)
    members["delisted"] = members["last_day"].map(lambda d: bool(d) and pd.Timestamp(d) < end)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    tag = args.asof.replace("-", "")
    members.to_csv(out / f"members_{tag}.csv", index=False)
    wide.to_parquet(out / f"returns_{tag}.parquet")
    print(f"wrote {out}/members_{tag}.csv and returns_{tag}.parquet: {wide.shape[0]} days "
          f"({wide.index[0].date()} to {wide.index[-1].date()}), {added} delisting returns added")
    for sector, part in members.groupby("sector", sort=False):
        gone = part[part["delisted"]]
        print(f"{sector}: {len(part)} stocks; delisted before {args.end}: "
              + (", ".join(f"{t} ({d})" for t, d in zip(gone["ticker"], gone["last_day"])) or "none"))
        print("   ", " ".join(part["ticker"]))


if __name__ == "__main__":
    main()
