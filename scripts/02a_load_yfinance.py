"""Step 2a — financial statements for every company from Yahoo Finance (yfinance): automatic, ~5 years.

Run:  python scripts/02a_load_yfinance.py            (all companies, ~3–5 min)
      python scripts/02a_load_yfinance.py INFY TCS   (only these)

Yahoo re-labels statements into its own line items, so we map them to the ones the ratio code uses and convert
₹ to ₹ crore (÷ 10^7). Rows are tagged source='Yahoo Finance'; NSE XBRL and Screener figures take priority for
the same period (config.FIN_SOURCE_PRIORITY), so Yahoo mainly fills gaps.

Currency: Yahoo reports some companies in US dollars (Infosys files its main accounts in USD). The loader reads
Yahoo's `financialCurrency`; if it is not INR, every money figure is converted at that currency's rate to the rupee
on the period-end date (Yahoo series e.g. USDINR=X). Share counts are not converted.
"""
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import universe  # noqa: E402
from src.db import replace_rows  # noqa: E402

CRORE = 1e7
SOURCE = "Yahoo Finance"
INCOME = {
    "Sales": ["Total Revenue", "Operating Revenue"],
    "Other Income": ["Other Non Operating Income Expenses", "Other Income Expense"],
    "Depreciation": ["Reconciled Depreciation", "Depreciation And Amortization In Income Statement",
                     "Depreciation Amortization Depletion Income Statement"],
    "Interest": ["Interest Expense", "Interest Expense Non Operating"],
    "Profit before tax": ["Pretax Income"],
    "Tax": ["Tax Provision"],
    "Net profit": ["Net Income Including Noncontrolling Interests", "Net Income", "Net Income Common Stockholders"],
    "Net profit to owners": ["Net Income Common Stockholders", "Net Income"],
    "EPS basic (₹)": ["Basic EPS"],
}
BALANCE = {
    "Equity Share Capital": ["Capital Stock", "Common Stock"],
    "_equity": ["Stockholders Equity", "Common Stock Equity"],
    "Borrowings": ["Total Debt"],
    "Receivables": ["Accounts Receivable", "Receivables"],
    "Net Block": ["Net PPE"],
    "Capital Work in Progress": ["Construction In Progress"],
    "Cash & Bank": ["Cash And Cash Equivalents"],
    "Total Assets": ["Total Assets"],
    "_shares": ["Ordinary Shares Number", "Share Issued"],
}
CASHFLOW = {
    "Cash from Operating Activity": ["Operating Cash Flow"],
    "Cash from Investing Activity": ["Investing Cash Flow"],
    "Cash from Financing Activity": ["Financing Cash Flow"],
    "Capital Expenditure": ["Capital Expenditure"],
    "_dividends": ["Cash Dividends Paid", "Common Stock Dividend Paid"],
}
NOT_MONEY = {"EPS basic (₹)", "_shares"}


def pick(stmt: pd.DataFrame, mapping: dict) -> pd.DataFrame:
    """Rows = our items, columns = period-end dates; money in ₹ crore."""
    out = {}
    if stmt is None or stmt.empty:
        return pd.DataFrame()
    idx = {str(i).strip().lower(): i for i in stmt.index}
    for item, names in mapping.items():
        for n in names:
            if n.lower() in idx:
                row = pd.to_numeric(stmt.loc[idx[n.lower()]], errors="coerce")
                out[item] = row if item in NOT_MONEY else row / CRORE
                break
    return pd.DataFrame(out).T


def to_rows(symbol: str, section: str, wide: pd.DataFrame) -> list[tuple]:
    rows = []
    for item, series in wide.iterrows():
        for d, v in series.dropna().items():
            rows.append((symbol, section, item, pd.Timestamp(d).strftime("%Y-%m-%d"), float(v), SOURCE))
    return rows


def fx_to_inr(currency: str, dates: list[str]) -> dict[str, float]:
    """Rate (₹ per 1 unit of `currency`) on or just before each date."""
    import yfinance as yf

    start = (pd.Timestamp(min(dates)) - pd.Timedelta(days=15)).strftime("%Y-%m-%d")
    h = yf.Ticker(f"{currency}INR=X").history(start=start, auto_adjust=False)["Close"].dropna()
    if h.empty:
        raise RuntimeError(f"no {currency}INR exchange rates from Yahoo")
    h.index = pd.to_datetime(h.index).tz_localize(None)
    return {d: float(h[h.index <= pd.Timestamp(d)].iloc[-1]) if (h.index <= pd.Timestamp(d)).any() else float(h.iloc[0])
            for d in set(dates)}


def to_inr(rows: list[tuple], currency: str, rates: dict[str, float] | None = None) -> list[tuple]:
    """Convert money figures from `currency` to ₹ at each period-end rate; share counts stay as they are."""
    if not currency or currency.upper() == "INR" or not rows:
        return rows
    rates = rates or fx_to_inr(currency.upper(), [r[3] for r in rows])
    keep = {"Adjusted Equity Shares in Cr"}
    return [r if r[2] in keep else (r[0], r[1], r[2], r[3], r[4] * rates[r[3]], r[5]) for r in rows]


def load_symbol(symbol: str, yahoo: str) -> list[tuple]:
    import yfinance as yf

    t = yf.Ticker(yahoo)
    try:
        currency = (t.info or {}).get("financialCurrency") or "INR"
    except Exception:
        currency = "INR"
    rows = []
    for section, stmt in (("annual_pl", t.income_stmt), ("quarterly", t.quarterly_income_stmt)):
        rows += to_rows(symbol, section, pick(stmt, INCOME))
    for stmt in (t.balance_sheet, t.quarterly_balance_sheet):
        b = pick(stmt, BALANCE)
        if b.empty:
            continue
        if "_equity" in b.index and "Equity Share Capital" in b.index:
            b.loc["Reserves"] = b.loc["_equity"] - b.loc["Equity Share Capital"]
        elif "_equity" in b.index:                       # no share-capital line → whole equity as reserves
            b.loc["Equity Share Capital"] = 0.0
            b.loc["Reserves"] = b.loc["_equity"]
        shares = b.loc["_shares"] / CRORE if "_shares" in b.index else None
        rows += to_rows(symbol, "balance_sheet", b.drop(index=[i for i in ("_equity", "_shares") if i in b.index]))
        if shares is not None:
            rows += to_rows(symbol, "derived", pd.DataFrame({"Adjusted Equity Shares in Cr": shares}).T)
    c = pick(t.cashflow, CASHFLOW)
    if not c.empty:
        if "_dividends" in c.index:                      # dividends paid in the year (approximates declared)
            rows += to_rows(symbol, "annual_pl", pd.DataFrame({"Dividend Amount": c.loc["_dividends"].abs()}).T)
            c = c.drop(index="_dividends")
        rows += to_rows(symbol, "cash_flow", c)
    if currency.upper() != "INR":
        print(f"   {symbol}: Yahoo reports in {currency} → converting to ₹ at period-end exchange rates")
    return to_inr(rows, currency)


def main():
    wanted = [a.upper() for a in sys.argv[1:] if not a.startswith("--")]
    comp = universe.companies()
    if comp.empty:
        sys.exit("Run scripts/00_universe.py first.")
    if wanted:
        comp = comp[comp["symbol"].isin(wanted)]
    all_rows, failed = [], []
    for i, r in enumerate(comp.itertuples(), 1):
        try:
            rows = load_symbol(r.symbol, r.yahoo)
            all_rows += rows
            q = sum(1 for x in rows if x[1] == "quarterly" and x[2] == "Sales")
            a = sum(1 for x in rows if x[1] == "annual_pl" and x[2] == "Sales")
            print(f"[{i}/{len(comp)}] {r.symbol}: {len(rows)} figures ({a} years, {q} quarters of sales)")
        except Exception as ex:
            failed.append(r.symbol)
            print(f"[{i}/{len(comp)}] {r.symbol}: failed ({ex})")
        time.sleep(0.5)
    if not all_rows:
        sys.exit("Nothing loaded from Yahoo.")
    new = pd.DataFrame(all_rows, columns=["symbol", "section", "item", "period_end", "value", "source"])
    allf = replace_rows("financials", new, ["symbol", "source"])
    print(f"\nfinancials: {allf['symbol'].nunique()} companies; sources: {allf['source'].value_counts().to_dict()}")
    if failed:
        print(f"Failed: {failed}")


if __name__ == "__main__":
    main()
