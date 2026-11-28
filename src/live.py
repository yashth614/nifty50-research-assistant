"""Live data: fetch the newest prices, announcements and news for ONE company from the APIs when it is asked about.

Hybrid design
- Fast-changing data (prices, NSE announcements, news) is fetched live, but only what is missing since the last
  stored row, and merged into data/research.db. Every other part of the app keeps reading the database, so the
  dashboard, ratios and peer table all see the fresh rows too.
- If an API fails or is slow (NSE blocks scripts now and then), the stored copy is used and the status says so.
- A company is refreshed at most once per LIVE_TTL_MIN minutes (default 15), so repeated questions stay fast.
- Documents (annual reports, concalls) stay in the local search index; no API searches them.

Each refresh returns a status dict, e.g.
  {"status": "live", "source": "NSE bhavcopy", "added": 2, "latest": "2026-11-27", "checked": "14:32"}
  {"status": "cached", "error": "NSE did not respond", "latest": "2026-11-25", "checked": "14:32"}
"""
import importlib.util
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from urllib.parse import quote_plus

import pandas as pd

from config import LIVE_DATA, LIVE_TIMEOUT_S, LIVE_TTL_MIN, PRICE_START
from src import universe
from src.db import connect, read_sql, table_exists

ROOT = Path(__file__).resolve().parents[1]
_net_pool = ThreadPoolExecutor(max_workers=8)     # network calls with a time limit
_job_pool = ThreadPoolExecutor(max_workers=3)     # refresh_all: one job per data type
_lock = threading.Lock()
_status: dict[tuple[str, str], dict] = {}       # (kind, symbol) -> last status
_checked_at: dict[tuple[str, str], float] = {}  # (kind, symbol) -> time.time() of the last attempt


@lru_cache(maxsize=None)
def _script(filename: str):
    """Reuse the download code in scripts/ (their names start with digits, so they are loaded by path)."""
    name = "s" + re.sub(r"\W", "_", filename.removesuffix(".py"))
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _timed(fn, *args, timeout: float | None = None):
    """Run a network call with a time limit, so a hung API never freezes the chat."""
    try:
        return _net_pool.submit(fn, *args).result(timeout=timeout or LIVE_TIMEOUT_S)
    except FutureTimeout:
        raise RuntimeError(f"no response within {timeout or LIVE_TIMEOUT_S:.0f} s")


def _upsert(table: str, df: pd.DataFrame, keys: list[str]) -> int:
    """Delete rows with the same key values as `df`, then append `df` (only the rows touched, not the whole table).
    Returns how many rows are genuinely new (their key was not stored before)."""
    if df.empty:
        return 0
    con = connect()
    try:
        cols = [r[1] for r in con.execute(f"pragma table_info({table})")]
        existed = 0
        if cols:
            df = df.reindex(columns=cols)
            where = " and ".join(f'"{k}" = ?' for k in keys)
            for vals in df[keys].astype(str).values.tolist():
                existed += con.execute(f"select count(*) from {table} where {where}", vals).fetchone()[0] > 0
                con.execute(f"delete from {table} where {where}", vals)
        df.to_sql(table, con, if_exists="append", index=False)
        con.commit()
        return len(df) - existed
    finally:
        con.close()


def _nse_prices(sym: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """One bhavcopy request for the missing days (the full download script retries 3 times; live calls must be quick)."""
    from nselib import capital_market

    return capital_market.price_volume_and_deliverable_position_data(
        symbol=sym, from_date=start.strftime("%d-%m-%Y"), to_date=end.strftime("%d-%m-%Y"))


def _now() -> str:
    return datetime.now().strftime("%H:%M")


def _run(kind: str, sym: str, fn, force: bool) -> dict:
    key = (kind, sym)
    if not LIVE_DATA:
        return {"status": "cached", "error": "live data switched off (LIVE_DATA=0)"}
    with _lock:
        recent = key in _checked_at and time.time() - _checked_at[key] < LIVE_TTL_MIN * 60
        if recent and not force:
            return _status[key]
        _checked_at[key] = time.time()
    try:
        st = {"status": "live", **fn(sym), "checked": _now()}
    except Exception as ex:
        st = {"status": "cached", "error": str(ex)[:160], "checked": _now()}
    _status[key] = st
    return st


# ---------------- prices ----------------
def _refresh_prices(sym: str) -> dict:
    p = _script("01_fetch_prices.py")
    last = read_sql("select date, close, adjusted from prices where symbol = ? order by date desc limit 1", (sym,)) \
        if table_exists("prices") else pd.DataFrame()
    last_date = pd.Timestamp(last["date"][0]) if len(last) else pd.Timestamp(PRICE_START) - pd.Timedelta(days=1)
    start, end = last_date + pd.Timedelta(days=1), pd.Timestamp.today().normalize()
    if pd.bdate_range(start, end).empty:                          # only a weekend since the last stored day
        return {"source": "stored prices", "added": 0, "latest": f"{last_date:%Y-%m-%d}"}
    adjusted = int(last["adjusted"][0]) if len(last) and pd.notna(last["adjusted"][0]) else 0
    df, errors = pd.DataFrame(), []
    if not adjusted:                                              # stored series is raw NSE bhavcopy
        try:
            df = p.clean(_timed(_nse_prices, sym, start, end), "NSE bhavcopy (nselib)")
        except Exception as ex:
            errors.append(f"NSE: {ex}")
    if df.empty:                                                  # Yahoo, raw prices to match the stored series
        try:
            yf_df = _timed(p.fetch_yahoo, universe.get(sym).get("yahoo") or f"{sym}.NS",
                           start.strftime("%Y-%m-%d"), bool(adjusted))
            df = p.clean(yf_df, "Yahoo Finance" + (" (adjusted)" if adjusted else ""))
        except Exception as ex:
            errors.append(f"Yahoo: {ex}")
    df = df[df["date"] > last_date] if not df.empty else df
    if df.empty:
        if errors and not any("returned no data" in e for e in errors if e.startswith("Yahoo")):
            raise RuntimeError("; ".join(errors))                 # (Yahoo "no data" = no new trading day, e.g. a holiday)
        return {"source": "NSE / Yahoo", "added": 0, "latest": f"{last_date:%Y-%m-%d}"}

    # A split or bonus inside the new days shows up as NSE's previous close being far below our last close.
    if "prev_close" in df and len(last):
        prev = pd.concat([pd.Series([float(last["close"][0])]), df["close"].iloc[:-1]], ignore_index=True)
        ratio = df["prev_close"].reset_index(drop=True) / prev
        events = [(f"{d:%Y-%m-%d}", round(1 / r, 2)) for d, r in zip(df["date"], ratio) if 0.05 < r < 0.8]
        if events:
            _upsert("splits", pd.DataFrame([(sym, d, r) for d, r in events], columns=["symbol", "date", "ratio"]),
                    ["symbol", "date"])
    df = df.copy()
    df.insert(0, "symbol", sym)
    df["adjusted"] = adjusted
    df["date"] = df["date"].dt.strftime("%Y-%m-%d")
    added = _upsert("prices", df, ["symbol", "date"])
    return {"source": df["source"].iloc[-1], "added": added, "latest": df["date"].iloc[-1]}


# ---------------- announcements ----------------
_nse = {"client": None, "made": 0.0}


def _nse_client():
    from src.nse import NSEClient

    if _nse["client"] is None or time.time() - _nse["made"] > 600:   # NSE cookies expire; re-warm every 10 min
        _nse["client"], _nse["made"] = NSEClient(pause=0.3), time.time()
    return _nse["client"]


def _refresh_announcements(sym: str) -> dict:
    a = _script("03_fetch_announcements.py")
    last = read_sql("select max(date) d from announcements where symbol = ?", (sym,))["d"][0] \
        if table_exists("announcements") else None
    days = 400 if not last else min(400, max(3, (datetime.now() - pd.Timestamp(last)).days + 2))
    to_d, from_d = datetime.now(), datetime.now() - pd.Timedelta(days=days)
    data = _timed(lambda: _nse_client().json("/api/corporate-announcements", {
        "index": "equities", "symbol": sym, "from_date": from_d.strftime("%d-%m-%Y"),
        "to_date": to_d.strftime("%d-%m-%Y")}))
    if data is None:
        raise RuntimeError("NSE did not respond (it sometimes blocks scripts)")
    rows = [{"symbol": sym, "date": a._get(r, "sort_date", "an_dt", "exchdisstime", "dt"),
             "subject": a._get(r, "desc", "subject"), "details": a._get(r, "attchmntText", "details", "smIndustry"),
             "category": a._get(r, "desc"), "url": a._get(r, "attchmntFile", "attachment"), "source": "NSE"}
            for r in (data if isinstance(data, list) else [])]
    df = pd.DataFrame(rows, columns=["symbol", "date", "subject", "details", "category", "url", "source"])
    added = 0
    if not df.empty:
        df["date"] = pd.to_datetime(df["date"], errors="coerce", format="mixed", dayfirst=True)
        df = df.dropna(subset=["date"])
        df["date"] = df["date"].dt.strftime("%Y-%m-%d %H:%M")
        for c in ("subject", "details", "category", "url"):
            df[c] = df[c].fillna("").astype(str)
        df = df.drop_duplicates(["date", "subject", "url"])
        added = _upsert("announcements", df, ["symbol", "date", "subject"])
    latest = read_sql("select max(date) d from announcements where symbol = ?", (sym,))["d"][0]
    return {"source": "NSE corporate announcements", "added": added, "latest": latest}


# ---------------- news ----------------
def _refresh_news(sym: str) -> dict:
    n = _script("04_fetch_news.py")
    aliases = universe.get(sym)["aliases"] or [sym]
    rx = n.alias_regex(aliases)
    q = " OR ".join(f'"{x}"' for x in aliases[:3]) + " share OR stock OR results"
    url = f"https://news.google.com/rss/search?q={quote_plus(q)}&hl=en-IN&gl=IN&ceid=IN:en"
    items = _timed(lambda: list(n.entries(url)))
    rows = [dict(e, symbol=sym, source="Google News") for e in items if rx.search(f"{e['title']} {e['summary']}")]
    df = pd.DataFrame(rows, columns=["symbol", "published", "title", "summary", "link", "source"])
    added = 0
    if not df.empty:
        df["published"] = pd.to_datetime(df["published"], errors="coerce", utc=True).dt.strftime("%Y-%m-%d %H:%M")
        df = df.drop_duplicates("link").drop_duplicates("title")
        added = _upsert("news", df, ["symbol", "link"])
    return {"source": "Google News RSS", "added": added, "latest": df["published"].max() if len(df) else None}


# ---------------- public API ----------------
def refresh_prices(sym: str, force: bool = False) -> dict:
    return _run("prices", sym.upper(), _refresh_prices, force)


def refresh_announcements(sym: str, force: bool = False) -> dict:
    return _run("announcements", sym.upper(), _refresh_announcements, force)


def refresh_news(sym: str, force: bool = False) -> dict:
    return _run("news", sym.upper(), _refresh_news, force)


def refresh_all(sym: str, force: bool = False) -> dict:
    """All three for one company, in parallel (used by the sidebar button)."""
    futs = {k: _job_pool.submit(f, sym, force) for k, f in
            (("prices", refresh_prices), ("announcements", refresh_announcements), ("news", refresh_news))}
    return {k: f.result() for k, f in futs.items()}


def label(st: dict) -> str:
    """Short text for source labels and the UI: 'live, checked 14:32' or 'cached copy (…)'."""
    if not st:
        return "stored copy"
    if st.get("status") == "live":
        return f"live, checked {st.get('checked', '')}"
    return f"stored copy — live update failed: {str(st.get('error', 'unknown error'))[:90]}"
