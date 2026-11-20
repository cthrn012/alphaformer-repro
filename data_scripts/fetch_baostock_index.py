#!/usr/bin/env python3
"""Build a Qlib dataset from Baostock for the historical members of one index.

Upstream's fetch_baostock_data.py crawls every A-share with 40 workers and needs
the official Qlib dataset for its index lists, and that dataset is no longer
downloadable. This script fetches only stocks that were in the index during the
requested window, and builds the index list from Baostock. Each stock goes
through upstream's own download job, so price adjustment matches upstream.

It resumes: finished stocks are skipped, so a wider window only adds new stocks.

    python data_scripts/fetch_baostock_index.py --start 2019-01-01 --end 2022-12-31

Membership is sampled on 1 January and 1 July. CSI indices rebalance in mid June
and mid December, so a change can appear up to about three weeks late.
"""
import argparse
import csv
import signal
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "third_party" / "alphagen" / "data_collection"))

import baostock as bs  # noqa: E402
import pandas as pd  # noqa: E402
from fetch_baostock_data import DataManager  # noqa: E402

INDEXES = {"csi300": bs.query_hs300_stocks, "csi500": bs.query_zz500_stocks}
BENCHMARKS = ["sh.000300", "sh.000905"]
ADJUST_DATE = "2009-01-01"  # the value upstream's __main__ uses
MEMBERS_DEADLINE = 60  # seconds for one membership query
STOCK_DEADLINE = 240  # seconds for one stock's basic info, factors and prices
ATTEMPTS = 3
UPSTREAM_RETRIES = 2  # upstream retries 20 times inside each query; too aggressive
BLOCKED = "10001011"  # Baostock's "blacklisted user" error code


class Blocked(BaseException):
    """Baostock has blocked this machine: stop everything instead of retrying."""


class Deadline(BaseException):
    """Baostock catches Exception around recv, so this must not be an Exception."""


@contextmanager
def deadline(seconds):
    """Baostock's recv can block forever, and a socket timeout does not stop it."""
    def expire(*_):
        raise Deadline()
    previous = signal.signal(signal.SIGALRM, expire)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


def login():
    with deadline(MEMBERS_DEADLINE):
        bs.login()


def with_retries(call, seconds):
    """Run call under a deadline, logging in again after each stall."""
    for attempt in range(1, ATTEMPTS + 1):
        try:
            with deadline(seconds):
                return call()
        except (Deadline, Exception) as error:  # stalls and Baostock network errors
            if BLOCKED in repr(error):
                raise Blocked(repr(error))
            reason = "stalled" if isinstance(error, Deadline) else repr(error)
            print(f"[retry] {reason}, attempt {attempt}/{ATTEMPTS}", flush=True)
            time.sleep(10 * attempt)
            try:
                login()
            except (Deadline, Exception):
                pass
    raise RuntimeError(f"still failing after {ATTEMPTS} attempts")


def manager(save_path, export_path, workers):
    return DataManager(save_path=str(save_path), qlib_export_path=export_path,
                       qlib_base_data_path=None, adjust_date=ADJUST_DATE,
                       max_workers=workers, max_retries=UPSTREAM_RETRIES)


def sample_dates(start, end):
    """1 January and 1 July from the sample at or before `start` through `end`."""
    dates = pd.date_range(f"{pd.Timestamp(start).year}-01-01", end, freq="6MS")
    earlier = [d for d in dates if d <= pd.Timestamp(start)]
    return [d.strftime("%Y-%m-%d") for d in dates if not earlier or d >= earlier[-1]]


def fetch_membership(index, dates, cache_path):
    """Return {date: [codes]}. An empty list means Baostock has nothing that early."""
    cached = {}
    if cache_path.exists():
        frame = pd.read_csv(cache_path, dtype=str, keep_default_na=False)
        for date, group in frame.groupby("date"):
            cached[date] = [code for code in group["code"] if code]
    missing = [date for date in dates if date not in cached]
    if missing:
        login()
    for date in missing:
        cached[date] = with_retries(lambda: query_members(index, date), MEMBERS_DEADLINE)
        print(f"[members] {index} {date}: {len(cached[date])}", flush=True)
        with cache_path.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["date", "code"])
            for known in sorted(cached):
                writer.writerows([known, code] for code in cached[known] or [""])
    return {date: cached[date] for date in dates}


def query_members(index, date):
    result = INDEXES[index](date=date)
    codes = []
    while result.error_code == "0" and result.next():
        codes.append(result.get_row_data()[1])
    if result.error_code != "0":
        raise RuntimeError(f"Membership query failed on {date}: {result.error_msg}")
    return codes


def fetch_stock(code, save_path, export_path):
    return with_retries(lambda: download(code, save_path, export_path), STOCK_DEADLINE)


def download(code, save_path, export_path):
    """Run upstream's download job for one stock in a worker process."""
    dm = manager(save_path, export_path, 1)
    basic = dm._fetch_basic_info_job(code)
    if basic.empty:
        return code, "no basic info"
    info = basic.iloc[0]
    earliest = max(pd.Timestamp(info["ipoDate"]) - pd.DateOffset(years=1),
                   pd.Timestamp("1990-12-19")).strftime("%Y-%m-%d")
    adjust = dm._fetch_adjust_factors_job(code, earliest)
    if adjust.empty:
        adjust = pd.DataFrame(columns=["code", "dividOperateDate", *dm._adjust_columns])
    dm._basic_info = basic.set_index("code")
    dm._adjust_factors = adjust.set_index(["code", "dividOperateDate"])
    dm._download_stock_data_job(code, info)
    return code, None


def fetch_all(codes, save_path, export_path, workers):
    k_data = save_path / "k_data"
    k_data.mkdir(parents=True, exist_ok=True)
    todo = sorted(code for code in codes if not (k_data / f"{code}.pkl").exists())
    print(f"[fetch] {len(codes)} stocks, {len(todo)} to download", flush=True)
    started, failures = time.time(), []
    with ProcessPoolExecutor(workers, initializer=login) as pool:
        jobs = {pool.submit(fetch_stock, code, save_path, export_path): code
                for code in todo}
        for done, job in enumerate(as_completed(jobs), start=1):
            code = jobs[job]
            try:
                problem = job.result()[1]
            except Blocked:
                for pending in jobs:  # Python 3.8 has no shutdown(cancel_futures=)
                    pending.cancel()
                raise SystemExit("Baostock has blocked this machine (error 10001011). "
                                 "Stopped without retrying. Finished stocks are kept.")
            except Exception as error:  # one bad stock should not lose the rest
                problem = repr(error)
            if problem:
                failures.append((code, problem))
                print(f"[fetch] FAILED {code}: {problem}", flush=True)
            if done % 25 == 0 or done == len(todo):
                print(f"[fetch] {done}/{len(todo)} in {time.time() - started:.0f}s, "
                      f"{len(failures)} failed", flush=True)
    return failures


def day_before(date):
    return (pd.Timestamp(date) - pd.Timedelta(days=1)).strftime("%Y-%m-%d")


def write_instruments(index, members, export_path):
    """Write instruments/<index>.txt, one row per contiguous membership span."""
    export = Path(export_path).expanduser()
    calendar = (export / "calendars" / "day.txt").read_text().split()
    dates = sorted(date for date, codes in members.items() if codes)
    spans, latest = [], {}
    for position, date in enumerate(dates):
        last = position + 1 == len(dates)
        end = calendar[-1] if last else day_before(dates[position + 1])
        for code in members[date]:
            symbol = f"{code[:2].upper()}{code[-6:]}"
            span = latest.get(symbol)
            if span is not None and span[2] == day_before(date):
                span[2] = end
            else:
                latest[symbol] = [symbol, date, end]
                spans.append(latest[symbol])
    path = export / "instruments" / f"{index}.txt"
    path.write_text("".join("\t".join(span) + "\n" for span in sorted(spans)))
    print(f"[instruments] {path}: {len(spans)} spans, "
          f"{len({s[0] for s in spans})} stocks, {dates[0]}..{calendar[-1]}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--index", choices=sorted(INDEXES), default="csi300")
    parser.add_argument("--start", required=True, help="first membership date needed")
    parser.add_argument("--end", required=True, help="last membership date needed")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--save-path", type=Path, default=ROOT / "data" / "baostock")
    parser.add_argument("--export-path", default="~/.qlib/qlib_data/cn_data_baostock_index")
    parser.add_argument("--members-only", action="store_true",
                        help="print membership coverage and stop")
    args = parser.parse_args()
    args.save_path.mkdir(parents=True, exist_ok=True)

    members = fetch_membership(args.index, sample_dates(args.start, args.end),
                               args.save_path / f"members_{args.index}.csv")
    codes = {code for listed in members.values() for code in listed}
    first = min((date for date, listed in members.items() if listed), default=None)
    print(f"[members] {args.index}: {len(codes)} unique stocks, first data {first}", flush=True)
    if args.members_only:
        return 0

    failures = fetch_all(codes | set(BENCHMARKS), args.save_path, args.export_path, args.workers)
    dm = manager(args.save_path, args.export_path, args.workers)
    dm._save_csv()
    dm._dump_qlib_data()
    write_instruments(args.index, members, args.export_path)
    print(f"[done] {len(failures)} failures: {failures[:10]}", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
