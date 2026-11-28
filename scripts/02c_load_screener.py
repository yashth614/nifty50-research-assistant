"""Step 2c (optional) — 10-year history from Screener.in "Export to Excel" files, for any companies you choose.

1. Log in (free) at screener.in, open https://www.screener.in/company/<SYMBOL>/consolidated/
2. Click "Export to Excel", save it as data/screener/<SYMBOL>.xlsx   (e.g. data/screener/INFY.xlsx)
3. Run:  python scripts/02c_load_screener.py

Reads each file's "Data Sheet" and writes financials(symbol, section, item, period_end, value, source='Screener.in')
in ₹ crore, plus meta(symbol, key, value). NSE XBRL figures still win for the same period.
"""
import sys
from collections import defaultdict
from datetime import date, datetime
from pathlib import Path

import openpyxl
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import SCREENER_DIR  # noqa: E402
from src import universe  # noqa: E402
from src.db import replace_rows  # noqa: E402

SECTION_KEYS = [("PROFIT", "annual_pl"), ("QUARTER", "quarterly"), ("BALANCE", "balance_sheet"),
                ("CASH", "cash_flow"), ("DERIVED", "derived"), ("PRICE", "price")]
ANNUAL_SECTIONS = {"annual_pl", "balance_sheet", "cash_flow"}


def _section_of(label: str):
    """Section headers are upper case in the sheet ('PROFIT & LOSS', 'CASH FLOW:'), except 'Quarters'."""
    up = label.upper()
    if not (label.isupper() or up.startswith("QUARTER")):
        return None
    return next((s for k, s in SECTION_KEYS if up.startswith(k)), None)


def _to_date(v):
    if isinstance(v, datetime):
        return v.date()
    if isinstance(v, date):
        return v
    if v is None:
        return None
    d = pd.to_datetime(str(v), errors="coerce")
    return None if pd.isna(d) else d.date()


def parse_data_sheet(path: Path):
    wb = openpyxl.load_workbook(path, data_only=True, read_only=True)
    if "Data Sheet" not in wb.sheetnames:
        raise RuntimeError(f"No 'Data Sheet' tab in {path}; tabs are {wb.sheetnames}")
    ws = wb["Data Sheet"]

    section, dates, last_annual_dates = None, [], []
    seen = defaultdict(int)
    records, meta = [], {}
    for row in ws.iter_rows(values_only=True):
        if not row or row[0] is None:
            continue
        label, vals = str(row[0]).strip(), list(row[1:])
        sec = _section_of(label)
        if sec:
            section, seen = sec, defaultdict(int)
            if sec in ("price", "derived"):
                dates = last_annual_dates
            if sec == "price":  # the 'PRICE:' row carries the year-end prices itself
                for d, v in zip(dates, vals):
                    if d and isinstance(v, (int, float)):
                        records.append((section, "Year-end price", d.isoformat(), float(v)))
            continue
        if label.lower().startswith("report date"):
            dates = [_to_date(v) for v in vals]
            if section in ANNUAL_SECTIONS:
                last_annual_dates = dates
            continue
        if section is None:  # header block: COMPANY NAME, Number of shares, Face Value, ...
            first = next((v for v in vals if v is not None), None)
            if first is not None:
                meta[label] = first
            continue
        seen[label] += 1
        item = label if seen[label] == 1 else f"{label} ({seen[label]})"  # e.g. 'Total' twice in BS
        for d, v in zip(dates, vals):
            if d and isinstance(v, (int, float)):
                records.append((section, item, d.isoformat(), float(v)))
    wb.close()
    fin = pd.DataFrame(records, columns=["section", "item", "period_end", "value"])
    fin["source"] = "Screener.in"
    meta_df = pd.DataFrame([(k, str(v)) for k, v in meta.items()], columns=["key", "value"])
    return fin, meta_df


def main():
    files = sorted(SCREENER_DIR.glob("*.xlsx"))
    if not files:
        sys.exit(f"No Screener files in {SCREENER_DIR} — this step is optional (see the docstring).")
    known = set(universe.symbols())
    fins, metas = [], []
    for f in files:
        sym = f.stem.upper()
        if known and sym not in known:
            print(f"  skip {f.name}: {sym} is not in the company list (name files by NSE symbol)")
            continue
        fin, meta = parse_data_sheet(f)
        if fin.empty:
            print(f"  {sym}: 0 values parsed — check that 'Data Sheet' has 'Report Date' rows")
            continue
        fins.append(fin.assign(symbol=sym))
        metas.append(meta.assign(symbol=sym))
        print(f"  {sym}: {len(fin)} values, {fin['period_end'].min()} → {fin['period_end'].max()}")
    if not fins:
        sys.exit("Nothing loaded.")
    new = pd.concat(fins, ignore_index=True)[["symbol", "section", "item", "period_end", "value", "source"]]
    allf = replace_rows("financials", new, ["symbol", "source"])
    replace_rows("meta", pd.concat(metas, ignore_index=True), ["symbol"])
    print(f"financials sources: {allf['source'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
