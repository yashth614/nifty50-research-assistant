"""Technical indicators and price statistics per company, from the NSE bhavcopy prices."""
import numpy as np
import pandas as pd

from src.db import read_sql, table_exists

PRICE_COLS = ["open", "high", "low", "last", "close", "prev_close", "vwap"]


def adjust_for_splits(df: pd.DataFrame, splits: pd.DataFrame) -> pd.DataFrame:
    """Divide prices before each ex-date by the split/bonus ratio (multiply volumes), so the series is continuous.
    A 1:1 bonus has ratio 2: ₹2,000 before the ex-date becomes ₹1,000, matching the post-bonus price."""
    if splits is None or splits.empty or df.empty:
        return df
    df = df.copy()
    raw = df["adjusted"].fillna(0).eq(0) if "adjusted" in df else pd.Series(True, index=df.index)
    for d, r in zip(pd.to_datetime(splits["date"]), splits["ratio"].astype(float)):
        if not r or r == 1:
            continue
        m = raw & (df.index < d)
        for c in PRICE_COLS:
            if c in df:
                df.loc[m, c] = df.loc[m, c] / r
        for c in ("volume", "deliv_qty"):
            if c in df:
                df.loc[m, c] = df.loc[m, c] * r
    return df


def load_prices(symbol: str) -> pd.DataFrame:
    if not table_exists("prices"):
        return pd.DataFrame()
    df = read_sql("select * from prices where symbol = ? order by date", (symbol.upper(),))
    if df.empty:
        return df
    df["date"] = pd.to_datetime(df["date"])
    df = df.set_index("date")
    if table_exists("splits"):
        df = adjust_for_splits(df, read_sql("select date, ratio from splits where symbol = ?", (symbol.upper(),)))
    return df


def load_index() -> pd.Series:
    if not table_exists("index_prices"):
        return pd.Series(dtype=float)
    df = read_sql("select date, close from index_prices order by date")
    return df.set_index(pd.to_datetime(df["date"]))["close"]


def rsi(close: pd.Series, n: int = 14) -> pd.Series:
    """Wilder's RSI: average gain / average loss with smoothing alpha = 1/n."""
    d = close.diff()
    gain, loss = d.clip(lower=0), -d.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    avg_loss = loss.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()
    return 100 - 100 / (1 + avg_gain / avg_loss)


def with_indicators(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    c = out["close"]
    for n in (20, 50, 200):
        out[f"sma{n}"] = c.rolling(n).mean()
    out["ema12"], out["ema26"] = c.ewm(span=12, adjust=False).mean(), c.ewm(span=26, adjust=False).mean()
    out["macd"] = out["ema12"] - out["ema26"]
    out["macd_signal"] = out["macd"].ewm(span=9, adjust=False).mean()
    out["rsi14"] = rsi(c)
    sd20 = c.rolling(20).std()
    out["bb_upper"], out["bb_lower"] = out["sma20"] + 2 * sd20, out["sma20"] - 2 * sd20
    if {"high", "low"}.issubset(out.columns):
        prev = c.shift(1)
        tr = pd.concat([out["high"] - out["low"], (out["high"] - prev).abs(), (out["low"] - prev).abs()], axis=1).max(axis=1)
        out["atr14"] = tr.ewm(alpha=1 / 14, adjust=False).mean()
    out["ret"] = c.pct_change()
    return out


def _ret(c: pd.Series, days: int):
    return round(100 * (c.iloc[-1] / c.iloc[-1 - days] - 1), 2) if len(c) > days else None


def max_drawdown(c: pd.Series) -> float:
    return round(100 * float((c / c.cummax() - 1).min()), 2)


def _f(v, nd=2):
    return None if v is None or pd.isna(v) else round(float(v), nd)


def snapshot(symbol: str) -> dict:
    px = load_prices(symbol)
    if px.empty:
        return {"error": f"No prices for {symbol} — run scripts/01_fetch_prices.py"}
    t = with_indicators(px)
    last, c = t.iloc[-1], t["close"]
    year = c.iloc[-252:]
    logr = np.log(c / c.shift(1)).dropna()
    snap = {
        "symbol": symbol.upper(), "date": t.index[-1].strftime("%Y-%m-%d"), "close (₹)": _f(last["close"]),
        "return 1M %": _ret(c, 21), "return 3M %": _ret(c, 63), "return 6M %": _ret(c, 126), "return 1Y %": _ret(c, 252),
        "52w high (₹)": _f(year.max()), "52w low (₹)": _f(year.min()),
        "% below 52w high": _f(100 * (1 - last["close"] / year.max())),
        "SMA50": _f(last["sma50"]), "SMA200": _f(last["sma200"]), "RSI14": _f(last["rsi14"]),
        "MACD": _f(last["macd"]), "MACD signal": _f(last["macd_signal"]),
        "volatility 1Y annualised %": _f(100 * logr.iloc[-252:].std() * np.sqrt(252)),
        "max drawdown 1Y %": max_drawdown(year), "max drawdown since start %": max_drawdown(c),
    }
    if "atr14" in t:
        snap["ATR14 (₹)"] = _f(last["atr14"])
    if "deliv_per" in t and t["deliv_per"].notna().any():
        snap["delivery % (20d avg)"] = _f(t["deliv_per"].iloc[-20:].mean())
    idx = load_index()
    if not idx.empty:
        r = pd.concat([c.pct_change(), idx.pct_change()], axis=1, join="inner").dropna().iloc[-252:]
        if len(r) > 60:
            snap["beta vs Nifty 50 (1Y)"] = _f(r.cov().iloc[0, 1] / r.iloc[:, 1].var())
    sma50, sma200, rs = last["sma50"], last["sma200"], last["rsi14"]
    snap["signals"] = {
        "price vs SMA50": "n/a" if pd.isna(sma50) else "above" if last["close"] > sma50 else "below",
        "price vs SMA200": "n/a" if pd.isna(sma200) else "above" if last["close"] > sma200 else "below",
        "SMA50 vs SMA200": "n/a" if pd.isna(sma200) else
        "golden cross (50 above 200)" if sma50 > sma200 else "death cross (50 below 200)",
        "RSI zone": "n/a" if pd.isna(rs) else "overbought (>70)" if rs > 70 else "oversold (<30)" if rs < 30 else "neutral (30–70)",
        "MACD": "bullish (above signal)" if last["macd"] > last["macd_signal"] else "bearish (below signal)",
    }
    snap["source"] = str(px["source"].iloc[-1]) if "source" in px else "prices table"
    return snap


def period_change(symbol: str, start: str, end: str | None = None) -> dict:
    px = load_prices(symbol)
    if px.empty:
        return {"error": f"No prices for {symbol}"}
    c = px["close"]
    s = c[c.index >= pd.Timestamp(start)]
    if end:
        s = s[s.index <= pd.Timestamp(end)]
    if len(s) < 2:
        return {"error": f"Not enough prices between {start} and {end}"}
    return {"symbol": symbol.upper(), "from": s.index[0].strftime("%Y-%m-%d"), "to": s.index[-1].strftime("%Y-%m-%d"),
            "close_from (₹)": _f(s.iloc[0]), "close_to (₹)": _f(s.iloc[-1]),
            "change %": _f(100 * (s.iloc[-1] / s.iloc[0] - 1)),
            "high in period (₹)": _f(s.max()), "low in period (₹)": _f(s.min()),
            "max drawdown in period %": max_drawdown(s)}


def price_on(symbol: str, date) -> float | None:
    """Close on or just before a date (for year-end P/E when Screener prices aren't loaded)."""
    px = load_prices(symbol)
    if px.empty:
        return None
    s = px["close"][px.index <= pd.Timestamp(date)]
    return float(s.iloc[-1]) if len(s) else None
