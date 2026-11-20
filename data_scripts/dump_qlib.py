#!/usr/bin/env python3
"""Convert per-symbol CSVs (from fetch_sp500_yahoo.py) into a Qlib data folder.

    .venv/bin/python data_scripts/dump_qlib.py

Uses upstream AlphaGen's own converter, then writes instruments/<name>.txt with
every symbol over its full date range.
"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "third_party" / "alphagen" / "data_collection"))

from qlib_dump_bin import DumpDataAll  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--csv", type=Path, default=ROOT / "data" / "sp500_yahoo" / "csv")
    parser.add_argument("--qlib-dir", default="~/.qlib/qlib_data/us_sp500_1d")
    parser.add_argument("--name", default="sp500")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    DumpDataAll(csv_path=str(args.csv), qlib_dir=args.qlib_dir, max_workers=args.workers,
                exclude_fields="date,symbol", symbol_field_name="symbol").dump()
    instruments = Path(args.qlib_dir).expanduser() / "instruments"
    spans = (instruments / "all.txt").read_text()
    (instruments / f"{args.name}.txt").write_text(spans)
    print(f"{instruments / (args.name + '.txt')}: {len(spans.splitlines())} symbols")
    return 0


if __name__ == "__main__":
    sys.exit(main())
