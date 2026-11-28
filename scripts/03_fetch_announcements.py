"""Step 3 — corporate announcements for every company from NSE (last N days).

Run:  python scripts/03_fetch_announcements.py            (last 400 days, all companies, ~2–4 min)
      python scripts/03_fetch_announcements.py 120 INFY   (last 120 days, only INFY)

Fallback if NSE blocks scripts: on nseindia.com → Corporate Filings → Announcements, search a symbol, click
"Download (.csv)" and save it as data/announcements/<SYMBOL>.csv; this script loads those files too.
Table announcements(symbol, date, subject, details, category, url, source). The attachment URLs are what
scripts/05_download_documents.py uses to fetch results, presentations and transcripts.
"""
import sys
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import DATA_DIR  # noqa: E402
from src import universe  # noqa: E402
from src.db import replace_rows  # noqa: E402
from src.nse import NSEClient  # noqa: E402

CSV_DIR = DATA_DIR / "announcements"


def _get(rec: dict, *keys, default=""):
    for k in keys:
        v = rec.get(k)
        if v not in (None, "", "-"):
            return str(v).strip()
    return default


def from_nse(nse: NSEClient, sym: str, days: int) -> pd.DataFrame:
    to_d, from_d = datetime.now(), datetime.now() - timedelta(days=days)
    data = nse.json("/api/corporate-announcements", {"index": "equities", "symbol": sym,
                                                    "from_date": from_d.strftime("%d-%m-%Y"),
                                                    "to_date": to_d.strftime("%d-%m-%Y")})
    rows = []
    for rec in data if isinstance(data, list) else []:
        rows.append({"symbol": sym,
                     "date": _get(rec, "sort_date", "an_dt", "exchdisstime", "dt"),
                     "subject": _get(rec, "desc", "subject"),
                     "details": _get(rec, "attchmntText", "details", "smIndustry"),
                     "category": _get(rec, "desc"),
                     "url": _get(rec, "attchmntFile", "attachment"),
                     "source": "NSE"})
    return pd.DataFrame(rows)


def from_csv(sym: str) -> pd.DataFrame:
    p = CSV_DIR / f"{sym}.csv"
    if not p.exists():
        return pd.DataFrame()
    df = pd.read_csv(p)
    cols = {c.lower().strip(): c for c in df.columns}

    def pick(*names):
        return next((cols[c] for c in cols if any(n in c for n in names)), None)

    return pd.DataFrame({"symbol": sym, "date": df[pick("broadcast", "date")] if pick("broadcast", "date") else "",
                         "subject": df[pick("subject")] if pick("subject") else "",
                         "details": df[pick("details", "desc")] if pick("details", "desc") else "",
                         "category": "", "url": df[pick("attachment")] if pick("attachment") else "", "source": "NSE CSV"})


def main():
    args = [a for a in sys.argv[1:]]
    days = int(args.pop(0)) if args and args[0].isdigit() else 400
    comp = universe.companies()
    if comp.empty:
        sys.exit("Run scripts/00_universe.py first.")
    syms = [a.upper() for a in args] or comp["symbol"].tolist()
    nse, frames, empty = NSEClient(), [], []
    for i, sym in enumerate(syms, 1):
        df = from_nse(nse, sym, days)
        csv = from_csv(sym)
        df = pd.concat([df, csv], ignore_index=True) if len(csv) else df
        print(f"[{i}/{len(syms)}] {sym}: {len(df)} announcements")
        if df.empty:
            empty.append(sym)
            continue
        frames.append(df)
    if not frames:
        sys.exit("No announcements — NSE may be blocking scripts; use the CSV fallback in the docstring.")
    ann = pd.concat(frames, ignore_index=True)
    ann["date"] = pd.to_datetime(ann["date"], errors="coerce", dayfirst=True)
    ann = ann.dropna(subset=["date"])
    ann["day"] = ann["date"].dt.date
    ann = ann.drop_duplicates(["symbol", "subject", "day", "url"]).drop(columns="day").sort_values("date", ascending=False)
    ann["date"] = ann["date"].dt.strftime("%Y-%m-%d %H:%M")
    for c in ("subject", "details", "category", "url"):
        ann[c] = ann[c].fillna("").astype(str)
    allA = replace_rows("announcements", ann, ["symbol"])
    print(f"\nannouncements: {len(allA):,} rows for {allA['symbol'].nunique()} companies")
    if empty:
        print(f"None found for: {empty}")


if __name__ == "__main__":
    main()
