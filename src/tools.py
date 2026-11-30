"""The tools the LLM can call. Each returns evidence items {"source": label, "content": ...}; the LLM loop gives
every distinct source an id (S1, S2, …) that the model must cite.

Every company-specific tool takes `company`: an NSE symbol (INFY) or a name/alias ('Infosys', 'L&T', 'HUL').
"""
import math

import numpy as np
import pandas as pd

from config import UNIVERSE_NAME
from src import live, ratios, technicals, universe
from src.db import read_sql, table_exists
from src.retrieval import DOC_TYPES, DocIndex

_index = None


def get_index() -> DocIndex:
    global _index
    if _index is None:
        _index = DocIndex()
    return _index


def _clean(obj):
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return None if math.isnan(float(obj)) or math.isinf(float(obj)) else round(float(obj), 2)
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


def _table(df: pd.DataFrame) -> dict:
    return _clean({idx: row.dropna().to_dict() for idx, row in df.iterrows()})


def ev(source: str, content) -> dict:
    return {"source": source, "content": _clean(content)}


class UnknownCompany(Exception):
    pass


def _sym(company: str | None) -> str:
    sym = universe.resolve(company)
    if not sym or (universe.symbols() and sym not in universe.symbols()):
        raise UnknownCompany(f"'{company}' is not a {UNIVERSE_NAME} company I know. Call list_companies to see the list.")
    return sym


def _name(sym: str) -> str:
    return f"{universe.get(sym)['short']} ({sym})"


# ---------------- tools ----------------
def list_companies(industry: str | None = None, query: str | None = None) -> list[dict]:
    df = universe.companies()[["symbol", "name", "industry"]]
    if industry:
        df = df[df["industry"].str.contains(industry, case=False, na=False)]
    if query:
        df = df[df["name"].str.contains(query, case=False, na=False) | df["symbol"].str.contains(query, case=False, na=False)]
    return [ev(f"{UNIVERSE_NAME} constituents list (niftyindices.com)",
               {"count": len(df), "companies": df.to_dict("records"),
                "industries": sorted(universe.companies()["industry"].dropna().unique().tolist())})]


def get_financials(company: str, statement: str = "quarterly", items: list[str] | None = None, last_n: int = 5) -> list[dict]:
    sym = _sym(company)
    df = ratios.quarterly_table(sym) if statement == "quarterly" else ratios.statement_table(sym, statement)
    if df.empty:
        return [ev(f"{_name(sym)} financial statements", f"No '{statement}' data loaded for {sym}.")]
    if items:
        keep = [c for c in df.columns if any(i.lower() in c.lower() for i in items)]
        df = df[keep] if keep else df
    return [ev(f"{_name(sym)} — {ratios.fin_source(sym)} — {statement} (₹ crore)", _table(df.tail(int(last_n))))]


def get_ratios(company: str, last_n: int = 5) -> list[dict]:
    sym = _sym(company)
    out = []
    ar = ratios.annual_ratios(sym)
    if not ar.empty:
        out.append(ev(f"{_name(sym)} — computed from {ratios.fin_source(sym)} annual data",
                      {"annual ratios": _table(ar.tail(int(last_n))), "growth": ratios.growth_summary(sym)}))
    v = ratios.valuation_now(sym)
    out.append(ev(f"{_name(sym)} — computed: latest NSE close ({v.get('price_date', '')}) + {ratios.fin_source(sym)}", v))
    return out


def explain_profit_change(company: str, period_to: str | None = None, period_from: str | None = None) -> list[dict]:
    sym = _sym(company)
    q = ratios.quarterly_table(sym)
    if q.empty:
        return [ev(f"{_name(sym)} quarterly results", "No quarterly data loaded.")]
    labels = list(q.index)
    period_to = (period_to or labels[-1]).upper()
    pairs = [(period_to, period_from.upper())] if period_from else []
    if not pairs:
        if period_to in labels:
            i = labels.index(period_to)
            if i >= 1:
                pairs.append((period_to, labels[i - 1]))
            if i >= 4:
                pairs.append((period_to, labels[i - 4]))
        elif period_to.startswith("FY"):
            pairs.append((period_to, f"FY{int(period_to[-2:]) - 1:02d}"))
        else:
            pairs.append((period_to, period_to))
    return [ev(f"{_name(sym)} — computed from {ratios.fin_source(sym)} — profit bridge {b} vs {a}",
               ratios.profit_bridge(sym, b, a)) for b, a in pairs]


def get_technicals(company: str, start_date: str | None = None, end_date: str | None = None) -> list[dict]:
    sym = _sym(company)
    st = live.refresh_prices(sym)                      # fetch any trading days missing since the last stored one
    snap = technicals.snapshot(sym)
    out = [ev(f"{_name(sym)} — computed from {snap.get('source', 'NSE bhavcopy')} up to {snap.get('date', '')} "
              f"({live.label(st)})", snap)]
    if start_date:
        out.append(ev(f"{_name(sym)} — prices {start_date} → {end_date or 'latest'}",
                      technicals.period_change(sym, start_date, end_date)))
    return out


def search_documents(query: str, company: str | None = None, doc_type: str | None = None,
                     period: str | None = None, k: int = 6) -> list[dict]:
    try:
        idx = get_index()
    except FileNotFoundError as ex:
        return [ev("document index", str(ex))]
    sym = _sym(company) if company else None
    hits = idx.search(query, symbol=sym, k=int(k), doc_type=doc_type, period=period)
    if not hits:
        return [ev("document index", f"No documents indexed for {sym or 'this query'}.")]
    out = []
    for h in hits:
        label = f"{h['symbol']}/{h['file']}, {h['loc']}" + (f" — {h['section'][:60]}" if h.get("section") else "")
        if h.get("url"):
            label += f" ({h['url']})"
        out.append(ev(label, h["text"]))
    return out


def get_announcements(company: str | None = None, days: int = 180, keyword: str | None = None, limit: int = 25) -> list[dict]:
    sym = _sym(company) if company else None
    st = live.refresh_announcements(sym) if sym else {}   # one company → check NSE for anything new first
    if not table_exists("announcements"):
        return [ev("announcements", "No announcements loaded — run scripts/03_fetch_announcements.py")]
    df = read_sql("select * from announcements" + (" where symbol = ?" if sym else ""), (sym,) if sym else ())
    df["dt"] = pd.to_datetime(df["date"], errors="coerce")
    df = df[df["dt"] >= pd.Timestamp.today() - pd.Timedelta(days=int(days))].sort_values("dt", ascending=False)
    if keyword:
        df = df[df["subject"].str.contains(keyword, case=False, na=False) | df["details"].str.contains(keyword, case=False, na=False)]
    rows = df.head(int(limit))
    if rows.empty:
        return [ev("announcements", f"No announcements for {sym or 'any company'} in the last {days} days matching '{keyword or ''}'.")]
    tag = f" [{live.label(st)}]" if sym else ""
    return [ev(f"{r.symbol} NSE announcement {r.date}: {r.subject[:80]}" + (f" ({r.url})" if r.url else "") + tag,
               {"company": r.symbol, "date": r.date, "subject": r.subject, "details": r.details[:800]})
            for r in rows.itertuples()]


def get_news(company: str | None = None, days: int = 30, keyword: str | None = None, limit: int = 20) -> list[dict]:
    sym = _sym(company) if company else None
    st = live.refresh_news(sym) if sym else {}            # one company → fetch the latest headlines first
    if not table_exists("news"):
        return [ev("news", "No news loaded — run scripts/04_fetch_news.py")]
    df = read_sql("select * from news" + (" where symbol = ?" if sym else ""), (sym,) if sym else ())
    df["dt"] = pd.to_datetime(df["published"], errors="coerce")
    df = df[df["dt"] >= pd.Timestamp.today() - pd.Timedelta(days=int(days))].sort_values("dt", ascending=False)
    if keyword:
        df = df[df["title"].str.contains(keyword, case=False, na=False) | df["summary"].str.contains(keyword, case=False, na=False)]
    rows = df.head(int(limit))
    if rows.empty:
        return [ev("news", f"No news for {sym or 'any company'} in the last {days} days.")]
    tag = f" [{live.label(st)}]" if sym else ""
    return [ev(f"{r.source} {r.published}: {r.title[:80]} ({r.link}){tag}",
               {"company": r.symbol, "title": r.title, "summary": r.summary})
            for r in rows.itertuples()]


PEER_METRICS = ["market cap (₹ cr)", "P/E", "P/B", "div yield %", "sales (₹ cr)", "sales growth %", "OPM %", "NPM %",
                "ROE %", "ROCE %", "debt/equity", "1Y return %", "RSI14", "% below 52w high", "beta"]


def compare_companies(companies: list[str] | None = None, industry: str | None = None, metrics: list[str] | None = None,
                      sort_by: str | None = None, top: int | None = None, ascending: bool = False) -> list[dict]:
    peers = ratios.peer_table()
    if peers.empty:
        return [ev("peer table", "No data loaded.")]
    if companies:
        syms = [_sym(c) for c in companies]
        peers = peers[peers["symbol"].isin(syms)]
    if industry:
        peers = peers[peers["industry"].str.contains(industry, case=False, na=False)]
    cols = [m for m in (metrics or PEER_METRICS) if m in peers.columns] or PEER_METRICS
    if sort_by and sort_by in peers:
        peers = peers.sort_values(sort_by, ascending=ascending, na_position="last")
    if top:
        peers = peers.head(int(top))
    table = peers.set_index("symbol")[["company", "industry", "latest FY", *[c for c in cols if c in peers]]]
    return [ev(f"{UNIVERSE_NAME} peer comparison — computed from each company's financials and NSE prices",
               {"companies": len(table), "metrics": _table(table)})]


DISPATCH = {f.__name__: f for f in (list_companies, get_financials, get_ratios, explain_profit_change, get_technicals,
                                     search_documents, get_announcements, get_news, compare_companies)}


# ---------------- JSON schemas for function calling ----------------
def _fn(name, description, properties, required=()):
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "properties": properties, "required": list(required)}}}


COMPANY = {"type": "string", "description": "NSE symbol (e.g. INFY, TCS, HDFCBANK) or company name"}
TOOLS = [
    _fn("list_companies", f"List the {UNIVERSE_NAME} companies with NSE symbols and industries. Use it to find symbols "
        "or all companies in an industry.",
        {"industry": {"type": "string"}, "query": {"type": "string", "description": "part of a name or symbol"}}),
    _fn("get_financials", "Reported financial statement figures for one company (₹ crore): revenue, expenses, profit, "
        "balance sheet, cash flow. Sources: NSE XBRL results, Screener.in, Yahoo Finance.",
        {"company": COMPANY, "statement": {"type": "string", "enum": ["quarterly", "annual_pl", "balance_sheet", "cash_flow"]},
         "items": {"type": "array", "items": {"type": "string"}, "description": "Optional, e.g. ['Sales','Net profit']"},
         "last_n": {"type": "integer"}}, ["company", "statement"]),
    _fn("get_ratios", "Computed ratios for one company: margins, ROE, ROCE, debt/equity, EPS, growth, CAGR, and current "
        "P/E, P/B, market cap, dividend yield.", {"company": COMPANY, "last_n": {"type": "integer"}}, ["company"]),
    _fn("explain_profit_change", "Line-by-line explanation of how one company's net profit changed between two periods. "
        "Defaults to its latest quarter vs the previous quarter and vs a year ago.",
        {"company": COMPANY, "period_to": {"type": "string", "description": "e.g. 'Q2FY27' or 'FY26'"},
         "period_from": {"type": "string"}}, ["company"]),
    _fn("get_technicals", "Technical indicators and price statistics for one company from NSE bhavcopy prices: SMA50/200, "
        "RSI, MACD, returns, 52-week range, volatility, drawdown, beta, delivery %. start_date gives the move over a period.",
        {"company": COMPANY, "start_date": {"type": "string", "description": "YYYY-MM-DD"},
         "end_date": {"type": "string"}}, ["company"]),
    _fn("search_documents", "Search filings: annual reports (strategy, MD&A, risk factors), results, press releases, "
        "investor presentations, earnings-call transcripts. Results include plain text, tables kept as Markdown "
        "(source label 'table'), scanned pages read by OCR ('OCR') and descriptions of charts and slides ('visual'). "
        "Give company to search one company; omit it to search all.",
        {"query": {"type": "string"}, "company": COMPANY, "doc_type": {"type": "string", "enum": DOC_TYPES},
         "period": {"type": "string", "description": "e.g. 'Q2FY27' or 'FY26'"}, "k": {"type": "integer"}}, ["query"]),
    _fn("get_announcements", "Recent NSE corporate announcements (results, board meetings, dividends, acquisitions, "
        "management changes) for one company, or all companies if omitted.",
        {"company": COMPANY, "days": {"type": "integer"}, "keyword": {"type": "string"}}),
    _fn("get_news", "Recent news headlines and summaries for one company, or all companies if omitted.",
        {"company": COMPANY, "days": {"type": "integer"}, "keyword": {"type": "string"}}),
    _fn("compare_companies", f"Compare {UNIVERSE_NAME} companies side by side (valuation, profitability, growth, "
        "returns). Filter by companies or industry, sort by a metric, take the top N. Use for 'which company has the "
        "highest ROE', 'compare TCS and Infosys', 'cheapest bank by P/B'.",
        {"companies": {"type": "array", "items": {"type": "string"}}, "industry": {"type": "string"},
         "metrics": {"type": "array", "items": {"type": "string", "enum": PEER_METRICS}},
         "sort_by": {"type": "string", "enum": PEER_METRICS}, "top": {"type": "integer"},
         "ascending": {"type": "boolean"}}),
]
