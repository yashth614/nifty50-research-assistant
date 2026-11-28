"""Fundamental and valuation ratios per company, computed in Python from the `financials` table (₹ crore).

The table can hold the same figure from several sources (NSE XBRL, Screener.in, Yahoo Finance). For each period
we take the highest-priority source that reports that period, then fill any missing line items from the others,
so a period's numbers come from one source wherever possible (FIN_SOURCE_PRIORITY in config.py).
"""
from functools import lru_cache

import numpy as np
import pandas as pd

from config import DB_PATH, FIN_SOURCE_PRIORITY
from src import technicals
from src.db import read_sql, table_exists
from src.periods import fy_label, q_label


# ---------- loading ----------
def _rows(symbol: str, section: str) -> pd.DataFrame:
    if not table_exists("financials"):
        return pd.DataFrame(columns=["item", "period_end", "value", "source"])
    return read_sql("select item, period_end, value, source from financials where symbol = ? and section = ?",
                    (symbol.upper(), section))


def pivot(symbol: str, section: str) -> pd.DataFrame:
    """Rows = period_end dates (ascending), columns = line items, best source per period."""
    df = _rows(symbol, section)
    if df.empty:
        return pd.DataFrame()
    rank = {s: i for i, s in enumerate(FIN_SOURCE_PRIORITY)}
    df["rank"] = df["source"].map(rank).fillna(len(rank))
    counts = df.groupby(["period_end", "source"]).size().reset_index(name="n")
    counts["rank"] = counts["source"].map(rank).fillna(len(rank))
    # primary source of a period = best-ranked source with at least 3 items for it
    primary = (counts[counts["n"] >= 3].sort_values(["period_end", "rank"]).drop_duplicates("period_end")
               .set_index("period_end")["source"])
    df["is_primary"] = df["source"] == df["period_end"].map(primary)
    df = df.sort_values(["period_end", "item", "is_primary", "rank"], ascending=[True, True, False, True])
    df = df.drop_duplicates(["period_end", "item"])
    df["period_end"] = pd.to_datetime(df["period_end"])
    return df.pivot_table(index="period_end", columns="item", values="value", aggfunc="first").sort_index()


def fin_source(symbol: str) -> str:
    """Where this company's figures came from, for citations, e.g. 'NSE XBRL + Yahoo Finance'."""
    if not table_exists("financials"):
        return "financial statements"
    src = read_sql("select distinct source from financials where symbol = ?", (symbol.upper(),))["source"].tolist()
    names = [s for s in FIN_SOURCE_PRIORITY if s in src] + [s for s in src if s not in FIN_SOURCE_PRIORITY]
    return " + ".join(names) if names else "financial statements"


def _col(df: pd.DataFrame, *names) -> pd.Series:
    lower = {c.lower(): c for c in df.columns}
    for n in names:
        if n.lower() in lower:
            return df[lower[n.lower()]].astype(float)
    return pd.Series(np.nan, index=df.index, dtype=float)


def _div(a, b):
    b = b.replace(0, np.nan) if isinstance(b, pd.Series) else (np.nan if b == 0 else b)
    return a / b


def _avg(s: pd.Series) -> pd.Series:
    """Average of opening and closing balance — matches a flow (a year's profit) with a stock (equity)."""
    return (s + s.shift(1)) / 2


def _label_index(df: pd.DataFrame, quarterly: bool) -> pd.DataFrame:
    out = df.copy()
    out.index = [q_label(d) if quarterly else fy_label(d) for d in out.index]
    return out


def statement_table(symbol: str, section: str) -> pd.DataFrame:
    df = pivot(symbol, section)
    return df if df.empty else _label_index(df, quarterly=(section == "quarterly"))


def _operating_profit(df: pd.DataFrame) -> pd.Series:
    """Operating profit = PBT + interest + depreciation − other income (the same as Sales − operating expenses)."""
    op = _col(df, "Operating Profit")
    calc = _col(df, "Profit before tax") + _col(df, "Interest").fillna(0) + _col(df, "Depreciation").fillna(0) \
        - _col(df, "Other Income").fillna(0)
    return op.fillna(calc)


# ---------- annual ratios ----------
def annual_ratios(symbol: str) -> pd.DataFrame:
    pl, bs, cf, dv, px = (pivot(symbol, s) for s in ("annual_pl", "balance_sheet", "cash_flow", "derived", "price"))
    if pl.empty:
        return pd.DataFrame()
    idx = pl.index

    def g(df, *names):
        return _col(df, *names).reindex(idx) if not df.empty else pd.Series(np.nan, index=idx)

    sales, net = g(pl, "Sales", "Revenue"), g(pl, "Net profit")
    op = _operating_profit(pl).reindex(idx)
    ebit = g(pl, "Profit before tax") + g(pl, "Interest").fillna(0)
    equity = g(bs, "Equity Share Capital") + g(bs, "Reserves")
    borrow = g(bs, "Borrowings").fillna(0)
    shares = g(dv, "Adjusted Equity Shares in Cr")
    price = g(px, "Year-end price")
    price = price.fillna(pd.Series([technicals.price_on(symbol, d) for d in idx], index=idx, dtype=float))
    eps = _div(net, shares)
    capex = (g(bs, "Net Block") + g(bs, "Capital Work in Progress").fillna(0)).diff() + g(pl, "Depreciation")
    cfo = g(cf, "Cash from Operating Activity")
    out = pd.DataFrame({
        "Sales": sales, "Operating profit": op, "OPM %": 100 * _div(op, sales),
        "Net profit": net, "NPM %": 100 * _div(net, sales),
        "EPS (₹)": eps, "DPS (₹)": _div(g(pl, "Dividend Amount"), shares),
        "Payout %": 100 * _div(g(pl, "Dividend Amount"), net),
        "ROE %": 100 * _div(net, _avg(equity)), "ROCE %": 100 * _div(ebit, _avg(equity + borrow)),
        "Debt/Equity": _div(borrow, equity), "Interest cover (x)": _div(ebit, g(pl, "Interest")),
        "Sales growth %": 100 * sales.pct_change(), "Profit growth %": 100 * net.pct_change(),
        "Cash from operations": cfo, "Free cash flow (approx)": cfo - capex,
        "Debtor days": 365 * _div(g(bs, "Receivables"), sales), "P/E at year-end": _div(price, eps),
    }, index=idx)
    return _label_index(out.round(2), quarterly=False)


def cagr(series: pd.Series, years: int) -> float:
    s = series.dropna()
    if len(s) <= years or s.iloc[-1 - years] <= 0 or s.iloc[-1] <= 0:
        return float("nan")
    return round(100 * ((s.iloc[-1] / s.iloc[-1 - years]) ** (1 / years) - 1), 2)


def growth_summary(symbol: str) -> dict:
    pl = pivot(symbol, "annual_pl")
    if pl.empty:
        return {}
    sales, net = _col(pl, "Sales", "Revenue"), _col(pl, "Net profit")
    return {f"{name} CAGR {n}y %": cagr(s, n) for name, s in (("Sales", sales), ("Net profit", net)) for n in (3, 5)}


# ---------- quarterly ----------
def quarterly_table(symbol: str) -> pd.DataFrame:
    q = pivot(symbol, "quarterly")
    if q.empty:
        return pd.DataFrame()
    sales, net = _col(q, "Sales", "Revenue"), _col(q, "Net profit")
    op = _operating_profit(q)
    exp = _col(q, "Expenses").fillna(sales - op)
    out = pd.DataFrame({
        "Sales": sales, "Expenses": exp, "Operating profit": op, "OPM %": 100 * _div(op, sales),
        "Other income": _col(q, "Other Income"), "Depreciation": _col(q, "Depreciation"),
        "Interest": _col(q, "Interest"), "Profit before tax": _col(q, "Profit before tax"),
        "Tax": _col(q, "Tax"), "Net profit": net,
        "Sales QoQ %": 100 * sales.pct_change(1, fill_method=None), "Sales YoY %": 100 * sales.pct_change(4, fill_method=None),
        "Profit QoQ %": 100 * net.pct_change(1, fill_method=None), "Profit YoY %": 100 * net.pct_change(4, fill_method=None),
    })
    out = out[out["Sales"].notna() | out["Net profit"].notna()]
    return _label_index(out.round(2), quarterly=True)


def _period_frame(symbol: str, label: str) -> pd.DataFrame:
    if label.upper().startswith("Q"):
        return quarterly_table(symbol)
    pl = pivot(symbol, "annual_pl")
    if pl.empty:
        return pd.DataFrame()
    sales, op = _col(pl, "Sales", "Revenue"), _operating_profit(pl)
    df = pd.DataFrame({"Sales": sales, "Expenses": sales - op, "Operating profit": op, "Other income": _col(pl, "Other Income"),
                       "Depreciation": _col(pl, "Depreciation"), "Interest": _col(pl, "Interest"),
                       "Profit before tax": _col(pl, "Profit before tax"), "Tax": _col(pl, "Tax"),
                       "Net profit": _col(pl, "Net profit")})
    return _label_index(df, quarterly=False)


def profit_bridge(symbol: str, period_to: str, period_from: str) -> dict:
    """ΔNet profit = ΔSales − ΔExpenses + ΔOther income − ΔDepreciation − ΔInterest − ΔTax + residual."""
    period_to, period_from = period_to.upper(), period_from.upper()
    df = _period_frame(symbol, period_to)
    if df.empty or period_to not in df.index or period_from not in df.index:
        return {"error": f"Periods not found for {symbol}. Available: {list(df.index)[-12:]}"}
    a, b = df.loc[period_from], df.loc[period_to]
    signs = {"Sales": 1, "Expenses": -1, "Other income": 1, "Depreciation": -1, "Interest": -1, "Tax": -1}
    contrib = {k: round(float(s * (b[k] - a[k])), 2) for k, s in signs.items() if pd.notna(a.get(k)) and pd.notna(b.get(k))}
    d_np = round(float(b["Net profit"] - a["Net profit"]), 2)
    return {
        "symbol": symbol.upper(), "from": period_from, "to": period_to, "units": "₹ crore",
        "net_profit_from": round(float(a["Net profit"]), 2), "net_profit_to": round(float(b["Net profit"]), 2),
        "net_profit_change": d_np,
        "net_profit_change_%": round(100 * d_np / a["Net profit"], 2) if a["Net profit"] else None,
        "contribution_to_profit_change (positive = helped profit)": dict(sorted(contrib.items(), key=lambda kv: -abs(kv[1]))),
        "other_items_residual (exceptional, minority, rounding)": round(d_np - sum(contrib.values()), 2),
        "line_items_from": {k: round(float(a[k]), 2) for k in signs if pd.notna(a.get(k))},
        "line_items_to": {k: round(float(b[k]), 2) for k in signs if pd.notna(b.get(k))},
    }


# ---------- valuation on the latest price ----------
def valuation_now(symbol: str) -> dict:
    px = technicals.load_prices(symbol)
    if px.empty:
        return {"symbol": symbol.upper(), "note": "No prices loaded."}
    price, pdate = float(px["close"].iloc[-1]), f"{px.index[-1]:%Y-%m-%d}"
    q, dv, bs, pl = (pivot(symbol, s) for s in ("quarterly", "derived", "balance_sheet", "annual_pl"))
    out = {"symbol": symbol.upper(), "price (₹)": round(price, 2), "price_date": pdate}
    shares = _col(dv, "Adjusted Equity Shares in Cr").dropna() if not dv.empty else pd.Series(dtype=float)
    if shares.empty:
        out["note"] = "Share count missing — load financials (yfinance/XBRL/Screener)."
        return out
    sh = float(shares.iloc[-1])
    mcap = price * sh
    out.update({"shares (crore)": round(sh, 2), "market cap (₹ crore)": round(mcap, 0)})
    net_q = _col(q, "Net profit").dropna() if not q.empty else pd.Series(dtype=float)
    sales_q = _col(q, "Sales", "Revenue").dropna() if not q.empty else pd.Series(dtype=float)
    if len(net_q) >= 4:
        ttm = float(net_q.iloc[-4:].sum())
        eps = ttm / sh
        out.update({"TTM net profit (₹ crore)": round(ttm, 0), "TTM EPS (₹)": round(eps, 2),
                    "P/E (TTM)": round(price / eps, 2) if eps > 0 else None, "earnings yield %": round(100 * eps / price, 2)})
    elif not pl.empty and _col(pl, "Net profit").notna().any():
        eps = float(_col(pl, "Net profit").dropna().iloc[-1]) / sh
        out.update({"last FY EPS (₹)": round(eps, 2), "P/E (last FY)": round(price / eps, 2) if eps > 0 else None})
    if len(sales_q) >= 4:
        out["P/S (TTM)"] = round(mcap / float(sales_q.iloc[-4:].sum()), 2)
    if not bs.empty:
        eq = (_col(bs, "Equity Share Capital") + _col(bs, "Reserves")).dropna()
        if not eq.empty and eq.iloc[-1] > 0:
            out["book value per share (₹)"] = round(float(eq.iloc[-1]) / sh, 2)
            out["P/B"] = round(mcap / float(eq.iloc[-1]), 2)
    if not pl.empty and _col(pl, "Dividend Amount").notna().any():
        dps = float(_col(pl, "Dividend Amount").dropna().iloc[-1]) / sh
        out.update({"last FY dividend per share (₹)": round(dps, 2), "dividend yield %": round(100 * dps / price, 2)})
    if not q.empty:
        out["latest quarter"] = q_label(q.index[-1])
    return out


# ---------- peers ----------
def _db_stamp() -> float:
    return DB_PATH.stat().st_mtime if DB_PATH.exists() else 0.0


@lru_cache(maxsize=2)
def _peer_table(_stamp: float) -> pd.DataFrame:
    from src import universe

    rows = []
    for c in universe.companies().itertuples():
        row = {"symbol": c.symbol, "company": universe.short_name(c.name), "industry": c.industry}
        try:
            v = valuation_now(c.symbol)
            ar = annual_ratios(c.symbol)
            last = ar.dropna(subset=["Sales"]).iloc[-1] if not ar.empty and ar["Sales"].notna().any() else None
            snap = technicals.snapshot(c.symbol)
            row.update({
                "market cap (₹ cr)": v.get("market cap (₹ crore)"), "P/E": v.get("P/E (TTM)", v.get("P/E (last FY)")),
                "P/B": v.get("P/B"), "div yield %": v.get("dividend yield %"),
                "latest FY": ar.dropna(subset=["Sales"]).index[-1] if last is not None else None,
                "sales (₹ cr)": None if last is None else last["Sales"],
                "sales growth %": None if last is None else last["Sales growth %"],
                "OPM %": None if last is None else last["OPM %"], "NPM %": None if last is None else last["NPM %"],
                "ROE %": None if last is None else last["ROE %"], "ROCE %": None if last is None else last["ROCE %"],
                "debt/equity": None if last is None else last["Debt/Equity"],
                "1Y return %": snap.get("return 1Y %"), "RSI14": snap.get("RSI14"),
                "% below 52w high": snap.get("% below 52w high"), "beta": snap.get("beta vs Nifty 50 (1Y)"),
            })
        except Exception as ex:  # one company's bad data shouldn't break the table
            row["note"] = str(ex)[:80]
        rows.append(row)
    return pd.DataFrame(rows)


def peer_table() -> pd.DataFrame:
    """Key metrics for every company (cached until the database changes)."""
    return _peer_table(_db_stamp()).copy()
