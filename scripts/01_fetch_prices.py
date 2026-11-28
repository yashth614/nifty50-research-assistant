"""Step 1 — daily prices for every company (NSE bhavcopy via nselib) + the Nifty 50 index.

Run:  python scripts/01_fetch_prices.py            (first run ~15–25 min; later runs only fetch new days)
      python scripts/01_fetch_prices.py --yahoo    (all from Yahoo Finance in ~1 minute; no delivery %)
      python scripts/01_fetch_prices.py INFY TCS   (only these symbols)

Splits and bonus issues: bhavcopy prices are raw, so a 1:1 bonus looks like a 50% crash. We store raw prices plus
a `splits` table (ex-date, ratio — from Yahoo's split history, or NSE's adjusted previous close), and
src/technicals.py divides earlier prices by the ratio when it reads them. Later runs only add new days.
Tables: prices(symbol, date, open, high, low, close, volume, …, deliv_per, source, adjusted), splits(symbol, date, ratio).
"""
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import INDEX_YAHOO, PRICE_START  # noqa: E402
from src import universe  # noqa: E402
from src.db import read_sql, table_exists, write_df  # noqa: E402

PATTERNS = {
    "date": ([["date"]], []), "series": ([["series"]], []), "prev_close": ([["prev", "close"]], []),
    "open": ([["open"]], ["interest"]), "high": ([["high"]], ["52"]), "low": ([["low"]], ["52"]),
    "last": ([["last"]], []), "close": ([["close"]], ["prev", "adj"]),
    "vwap": ([["average"], ["avg"], ["vwap"]], []),
    "volume": ([["total", "traded", "quantity"], ["ttl", "trd", "qnty"], ["volume"]], []),
    "turnover": ([["turnover"]], []), "trades": ([["trades"]], []),
    "deliv_qty": ([["deliverable", "qty"], ["deliv", "qty"]], ["%", "per", "dly"]),
    "deliv_per": ([["dly"], ["deliv", "per"], ["%"]], []),
}


def _norm(col) -> str:
    return re.sub(r"[^a-z0-9%]", "", str(col).lower())


def map_columns(df: pd.DataFrame) -> pd.DataFrame:
    found, used = {}, set()
    normed = {c: _norm(c) for c in df.columns}
    for target, (alternatives, exclude) in PATTERNS.items():
        for tokens in alternatives:
            hit = next((c for c, n in normed.items()
                        if c not in used and all(t in n for t in tokens) and not any(x in n for x in exclude)), None)
            if hit is not None:
                found[hit] = target
                used.add(hit)
                break
    return df[list(found)].rename(columns=found)


def to_num(s: pd.Series) -> pd.Series:
    s = s.astype(str).str.replace(",", "", regex=False).str.strip()
    return pd.to_numeric(s.replace(["-", "", "nan", "None"], np.nan), errors="coerce")


def clean(raw: pd.DataFrame, source: str) -> pd.DataFrame:
    df = map_columns(raw)
    if "date" not in df or "close" not in df:
        raise RuntimeError(f"Could not find date/close columns in: {list(raw.columns)}")
    if "series" in df:
        df = df[df["series"].astype(str).str.strip().str.upper() == "EQ"]
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], dayfirst=True, errors="coerce")
    for c in df.columns:
        if c not in ("date", "series"):
            df[c] = to_num(df[c])
    df = df.dropna(subset=["date", "close"]).drop_duplicates("date").sort_values("date")
    df["source"] = source
    return df.drop(columns=["series"], errors="ignore").reset_index(drop=True)


def fetch_nselib(symbol: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    from nselib import capital_market

    frames, s = [], start
    while s <= end:
        e = min(s + pd.DateOffset(years=1) - pd.Timedelta(days=1), end)
        for attempt in range(3):
            try:
                frames.append(capital_market.price_volume_and_deliverable_position_data(
                    symbol=symbol, from_date=s.strftime("%d-%m-%Y"), to_date=e.strftime("%d-%m-%Y")))
                break
            except Exception:
                time.sleep(4)
        time.sleep(1.2)
        s = e + pd.Timedelta(days=1)
    if not frames:
        raise RuntimeError("nselib returned no data")
    return pd.concat(frames, ignore_index=True)


def fetch_yahoo(ticker: str, start: str, adjusted: bool) -> pd.DataFrame:
    import yfinance as yf

    df = yf.Ticker(ticker).history(start=start, auto_adjust=adjusted).reset_index()
    if df.empty:
        raise RuntimeError(f"Yahoo returned no data for {ticker}")
    df["Date"] = pd.to_datetime(df["Date"]).dt.tz_localize(None)
    return df


def yahoo_splits(ticker: str) -> pd.Series:
    try:
        import yfinance as yf

        s = yf.Ticker(ticker).splits
        s.index = pd.to_datetime(s.index).tz_localize(None)
        return s[s > 0]
    except Exception:
        return pd.Series(dtype=float)


def detect_splits(df: pd.DataFrame, yahoo: pd.Series) -> list[tuple[str, float]]:
    """Split/bonus events as (ex-date, ratio). Yahoo's split history first; otherwise NSE's own signal:
    on an ex-date NSE quotes the previous close already adjusted, so prev_close(t) / close(t−1) ≈ 1/ratio."""
    events = [(pd.Timestamp(d).strftime("%Y-%m-%d"), float(r)) for d, r in yahoo.items() if r and r != 1]
    if not events and "prev_close" in df:
        d = df.sort_values("date").reset_index(drop=True)
        ratio = d["prev_close"] / d["close"].shift(1)
        for i in ratio[(ratio < 0.8) & (ratio > 0.05)].index:
            events.append((pd.Timestamp(d.loc[i, "date"]).strftime("%Y-%m-%d"), round(1 / ratio[i], 2)))
    return events


def main():
    use_yahoo = "--yahoo" in sys.argv
    wanted = [a.upper() for a in sys.argv[1:] if not a.startswith("--")]
    comp = universe.companies()
    if comp.empty:
        sys.exit("Run scripts/00_universe.py first.")
    if wanted:
        comp = comp[comp["symbol"].isin(wanted)]
    old = read_sql("select * from prices") if table_exists("prices") else pd.DataFrame()
    old_splits = read_sql("select * from splits") if table_exists("splits") else pd.DataFrame(columns=["symbol", "date", "ratio"])
    end = pd.Timestamp.today().normalize()
    new_rows, new_splits, problems = [], [], []
    for i, r in enumerate(comp.itertuples(), 1):
        have = old[old["symbol"] == r.symbol] if len(old) else old
        nse_have = len(have) and (have["adjusted"] == 0).all() if "adjusted" in have else False
        start = pd.Timestamp(have["date"].max()) + pd.Timedelta(days=1) if nse_have and not use_yahoo else pd.Timestamp(PRICE_START)
        if start > end:
            print(f"[{i}/{len(comp)}] {r.symbol}: up to date")
            continue
        try:
            if use_yahoo:
                raise RuntimeError("--yahoo")
            df = clean(fetch_nselib(r.symbol, start, end), "NSE bhavcopy (nselib)")
            df["adjusted"] = 0                                # raw prices; split adjustment applied when read
            full = pd.concat([have.assign(date=pd.to_datetime(have["date"])), df]) if nse_have else df
            events = detect_splits(full, yahoo_splits(r.yahoo))
            new_splits += [(r.symbol, d, ratio) for d, ratio in events]
            replace_old = not nse_have
        except Exception as ex:
            if not use_yahoo:
                print(f"[{i}/{len(comp)}] {r.symbol}: nselib failed ({ex}) → Yahoo")
            try:
                df = clean(fetch_yahoo(r.yahoo, PRICE_START, adjusted=True), "Yahoo Finance (adjusted)")
                df["adjusted"], events, replace_old = 1, [], True
            except Exception as ex2:
                problems.append(r.symbol)
                print(f"   no prices for {r.symbol} ({ex2})")
                continue
        df.insert(0, "symbol", r.symbol)
        df["replace_old"] = replace_old
        new_rows.append(df)
        print(f"[{i}/{len(comp)}] {r.symbol}: +{len(df)} rows to {df['date'].max():%Y-%m-%d} ({df['source'].iloc[-1]})"
              + (f"  splits/bonus: {events}" if events else ""))
    if new_rows:
        new = pd.concat(new_rows, ignore_index=True)
        new["date"] = pd.to_datetime(new["date"]).dt.strftime("%Y-%m-%d")
        replaced = set(new.loc[new["replace_old"], "symbol"])
        keep = old[~old["symbol"].isin(replaced)] if len(old) else old
        allp = pd.concat([keep, new.drop(columns="replace_old")], ignore_index=True)
        allp = allp.drop_duplicates(["symbol", "date"], keep="last").sort_values(["symbol", "date"])
        write_df(allp, "prices")
        touched = {d.iloc[0]["symbol"] for d in new_rows}
        sp = pd.concat([old_splits[~old_splits["symbol"].isin(touched)],
                        pd.DataFrame(new_splits, columns=["symbol", "date", "ratio"])], ignore_index=True)
        write_df(sp.drop_duplicates(["symbol", "date"]), "splits")
        print(f"\nprices: {allp['symbol'].nunique()} companies, {len(allp):,} rows · split/bonus events: {len(sp)}")
    if problems:
        print(f"No prices for: {problems}")
    try:
        idx = clean(fetch_yahoo(INDEX_YAHOO, PRICE_START, adjusted=True), "Yahoo Finance ^NSEI")
        idx["date"] = idx["date"].dt.strftime("%Y-%m-%d")
        write_df(idx[["date", "close", "source"]], "index_prices")
        print(f"Nifty 50 index: {len(idx)} rows")
    except Exception as ex:
        print(f"Nifty download failed ({ex}); beta will be unavailable.")


if __name__ == "__main__":
    main()
