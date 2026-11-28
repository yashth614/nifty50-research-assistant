"""Structured research report: computed tables + LLM-written sections, all with source ids."""
from datetime import date

import pandas as pd

from config import UNIVERSE_NAME
from src import universe
from src import ratios, technicals
from src.llm import Agent, SourceRegistry

SECTIONS = [
    ("Latest quarter performance",
     "Summarise {name}'s latest reported quarter: revenue, operating margin and net profit versus the previous quarter "
     "and the same quarter last year, and the main reasons management gave."),
    ("Why did profit change?",
     "Did {name}'s net profit rise or fall in the latest quarter versus the previous quarter and versus a year ago? "
     "Use explain_profit_change, then explain the biggest drivers using management commentary."),
    ("Management commentary and outlook",
     "What did {name}'s management say about demand, margins, growth and outlook in the latest results and earnings call?"),
    ("Key risks",
     "What are the major risks for {name} according to its annual report, results and earnings calls? "
     "Group them into business, financial and regulatory/other risks."),
    ("Position versus industry peers",
     "Compare {name} with the other {UNIVERSE} companies in its industry ({industry}) on valuation, profitability and "
     "growth using compare_companies, and say where it stands."),
    ("Recent announcements and news",
     "Summarise {name}'s corporate announcements from the last 120 days and news from the last 30 days, most important first."),
]

DISCLAIMER = ("Generated automatically from NSE/SEC filings, NSE XBRL / Screener.in / Yahoo Finance figures and NSE prices for research and "
              "education. Not investment advice. Check figures against the cited sources.")


def md_table(df: pd.DataFrame, max_cols: int = 8) -> str:
    if df is None or df.empty:
        return "_No data._\n"
    df = df.iloc[:, :max_cols]
    head = "| | " + " | ".join(map(str, df.columns)) + " |"
    sep = "|---" * (len(df.columns) + 1) + "|"
    rows = ["| " + str(i) + " | " + " | ".join("" if pd.isna(v) else f"{v:,.2f}" if isinstance(v, float) else str(v)
                                              for v in r) + " |" for i, r in df.iterrows()]
    return "\n".join([head, sep, *rows]) + "\n"


def kv_table(d: dict) -> str:
    rows = [f"| {k} | {v} |" for k, v in d.items() if not isinstance(v, dict)]
    return "| Metric | Value |\n|---|---|\n" + "\n".join(rows) + "\n"


def build_report(agent: Agent, symbol: str, progress=None) -> str:
    c = universe.get(symbol)
    sym, name = c["symbol"], c["short"]
    reg = SourceRegistry()
    md = [f"# {name} (NSE: {sym}) — Research report", f"_{c.get('industry', '')} · Generated {date.today():%d %b %Y}. {DISCLAIMER}_\n"]
    src = ratios.fin_source(sym)

    val = ratios.valuation_now(sym)
    snap = technicals.snapshot(sym)
    if "price_date" in val:
        sid_v = reg.add(f"{name} ({sym}) — computed: latest NSE close ({val['price_date']}) + {src}")
        md += ["## 1. Snapshot", f"Source: [{sid_v}]\n", kv_table(val)]
    sid_f = reg.add(f"{name} ({sym}) — computed from {src} annual data")
    sid_q = reg.add(f"{name} ({sym}) — {src} — quarterly (₹ crore)")
    ar, q = ratios.annual_ratios(sym), ratios.quarterly_table(sym)
    md += ["## 2. Financial performance", f"Annual (₹ crore, ratios in %) [{sid_f}]\n",
           md_table(ar.tail(5)[["Sales", "Operating profit", "OPM %", "Net profit", "NPM %", "EPS (₹)", "ROE %", "ROCE %"]]
                    if not ar.empty else ar),
           f"\nLast 5 quarters (₹ crore) [{sid_q}]\n",
           md_table(q.tail(5)[["Sales", "Operating profit", "OPM %", "Net profit", "Sales YoY %", "Profit YoY %"]]
                    if not q.empty else q)]
    if "error" not in snap:
        sid_t = reg.add(f"{name} ({sym}) — computed from {snap.get('source', 'NSE bhavcopy')} up to {snap.get('date', '')}")
        md += ["## 3. Price and technical view", f"Source: [{sid_t}]\n", kv_table(snap),
               "\n".join(f"- **{k}:** {v}" for k, v in snap.get("signals", {}).items()) + "\n"]

    for n, (title, prompt) in enumerate(SECTIONS, start=4):
        if progress:
            progress(f"Writing: {title}")
        try:
            res = agent.ask(prompt.format(name=f"{name} ({sym})", UNIVERSE=UNIVERSE_NAME, industry=c.get("industry", "")),
                            registry=reg, company=sym)
            body = res["answer"]
            if res["unverified_numbers"]:
                body += f"\n\n> ⚠️ Numbers not found in the sources (check manually): {res['unverified_numbers']}"
        except Exception as ex:
            body = f"_Could not generate this section: {ex}_"
        md += [f"## {n}. {title}", body, ""]

    md += ["## Sources", *[f"- **[{sid}]** {label}" for sid, label in reg.items]]
    return "\n".join(md)


def to_html(md: str) -> str:
    try:
        import markdown

        body = markdown.markdown(md, extensions=["tables"])
    except ImportError:
        import html

        body = f"<pre>{html.escape(md)}</pre>"
    css = ("body{font-family:system-ui,sans-serif;max-width:900px;margin:40px auto;line-height:1.55;color:#222}"
           "table{border-collapse:collapse;margin:8px 0;font-size:13px}td,th{border:1px solid #ccc;padding:4px 8px}"
           "th{background:#f3f3f3}h1{font-size:24px}h2{font-size:18px;margin-top:28px;border-bottom:1px solid #ddd}"
           "blockquote{color:#8a5a00;background:#fff6e0;margin:8px 0;padding:6px 12px}")
    return f"<!doctype html><html><head><meta charset='utf-8'><title>Research report</title><style>{css}</style></head><body>{body}</body></html>"
