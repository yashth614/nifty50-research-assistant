"""Nifty 50 AI Stock Research Assistant — Streamlit app.

Run:  streamlit run app.py
Tabs: Dashboard · Peers · Ask (chatbot) · Announcements & News · Report — for the company picked in the sidebar.
"""
import hmac
import os
import sys
import traceback
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.bootstrap import ensure_data, secrets_to_env  # noqa: E402

secrets_to_env()                       # Streamlit Cloud "Secrets" → environment variables, before config is read
from config import DATA_DIR, INDEX_DIR, LIVE_DATA, LIVE_TTL_MIN, LLM_API_KEY, LLM_BASE_URL, LLM_MODEL, REPORT_DIR, UNIVERSE_NAME  # noqa: E402
from src import live, ratios, technicals, universe  # noqa: E402
from src.db import read_sql, table_exists  # noqa: E402

st.set_page_config(page_title=f"{UNIVERSE_NAME} research assistant", layout="wide")

# Optional password (set APP_PASSWORD in .env or Streamlit secrets) so a public link can't spend your LLM credit.
if os.getenv("APP_PASSWORD"):
    if not st.session_state.get("authed"):
        st.title(f"{UNIVERSE_NAME} research assistant")
        pw = st.text_input("Password", type="password")
        if pw and hmac.compare_digest(pw, os.environ["APP_PASSWORD"]):
            st.session_state["authed"] = True
            st.rerun()
        if pw:
            st.error("Wrong password.")
        st.stop()


@st.cache_resource(show_spinner=False)
def _data_ready(repo: str) -> str | None:
    # Cached per DATA_REPO value, so adding or changing the secret later triggers a fresh download attempt.
    return ensure_data(DATA_DIR)       # deployed: download research.db + index from DATA_REPO on first start


try:
    with st.spinner("First start: downloading the research data (about 400 MB, 1–2 minutes)…"):
        _data_ready(os.getenv("DATA_REPO", ""))
except Exception as ex:
    st.error(f"Could not download the data from DATA_REPO ({os.getenv('DATA_REPO')}): {str(ex)[:300]}")
    st.stop()

if not (DATA_DIR / "research.db").exists():
    st.error("No data found. Locally: run the scripts in README → 'Load the data'. Deployed on Streamlit Cloud: "
             "add DATA_REPO (and HF_TOKEN for a private dataset) under Manage app → Settings → Secrets, "
             "then Reboot app. Secrets seen by the app: "
             + (", ".join(k for k in ("LLM_API_KEY", "DATA_REPO", "HF_TOKEN", "APP_PASSWORD") if os.getenv(k)) or "none"))
    st.stop()


def count(table: str, col: str = "symbol") -> int:
    return int(read_sql(f"select count(distinct {col}) n from {table}")["n"][0]) if table_exists(table) else 0


# ---------------- sidebar ----------------
with st.sidebar:
    comp = universe.companies()
    if comp.empty:
        st.error("No companies yet — run `python scripts/00_universe.py`.")
        st.stop()
    labels = {r.symbol: f"{universe.short_name(r.name)} ({r.symbol})" for r in comp.itertuples()}
    syms = list(labels)
    default = universe.default_symbol()
    SYM = st.selectbox("Company", syms, index=syms.index(default) if default in syms else 0, format_func=labels.get)
    INFO = universe.get(SYM)
    st.caption(f"{INFO.get('industry', '')} · {len(syms)} companies in {UNIVERSE_NAME}")

    # Live data: check the APIs for anything new for this company (at most once per LIVE_TTL_MIN minutes),
    # merge it into the database, then the whole app reads the database as before.
    st.header("Live data")
    if not LIVE_DATA:
        st.caption("Off (LIVE_DATA=0 in .env) — showing the stored data.")
    else:
        force = st.button("🔄 Update now", help="Fetch the latest prices, NSE announcements and news for this company")
        with st.spinner(f"Checking for new data for {SYM}…"):
            LIVE = live.refresh_all(SYM, force=force)
        if any(v.get("added") for v in LIVE.values()):
            st.cache_data.clear()                     # new rows → recompute charts, ratios and the peer table
        for k, v in LIVE.items():
            ok = v.get("status") == "live"
            st.write(("✅ " if ok else "⚠️ ") + f"{k.capitalize()}: "
                     + (f"latest {str(v.get('latest') or '—')[:16]}" + (f" (+{v['added']} new)" if v.get("added") else "")
                        if ok else "using stored copy"))
            if not ok:
                st.caption(v.get("error", ""))
        st.caption(f"Checked {next(iter(LIVE.values())).get('checked', '')}; re-checked every {LIVE_TTL_MIN:g} min.")

    st.header("LLM")
    # Settings come only from the .env file — the key is never shown in the app.
    base_url, model, api_key = LLM_BASE_URL, LLM_MODEL, LLM_API_KEY
    if not api_key or api_key.startswith("paste_"):
        st.warning("No API key found — add LLM_API_KEY to the .env file and restart the app.")
    if st.button("Test LLM connection"):
        try:
            from openai import OpenAI

            r = OpenAI(base_url=base_url, api_key=api_key or "not-needed").chat.completions.create(
                model=model, messages=[{"role": "user", "content": "Reply with the single word OK."}])
            st.success(f"Connected to {model} — it replied: {(r.choices[0].message.content or '').strip()[:40]}")
        except Exception as ex:
            msg = str(ex).replace(api_key, "•••") if api_key else str(ex)   # never echo the key in an error
            st.error(f"Connection failed: {msg[:300]}")

    st.header("Data status")
    n = len(syms)
    docs_indexed = (INDEX_DIR / "chunks.db").exists() or (INDEX_DIR / "chunks.jsonl").exists()
    for label, have in [("Prices", count("prices")), ("Financials", count("financials")),
                        ("Announcements", count("announcements")), ("News", count("news"))]:
        st.write(("✅ " if have >= n * 0.8 else "⚠️ " if have else "❌ ") + f"{label}: {have}/{n}")
    st.write(("✅ " if docs_indexed else "❌ ") + "Document index")
    st.caption("Research tool, not investment advice.")


@st.cache_resource(show_spinner=False)
def get_agent(base_url, api_key, model):
    from src.llm import Agent

    return Agent(base_url=base_url, api_key=api_key, model=model)


@st.cache_data(ttl=600)
def prices_with_indicators(sym):
    px = technicals.load_prices(sym)
    return technicals.with_indicators(px) if not px.empty else px


@st.cache_data(ttl=600)
def fundamentals(sym):
    return ratios.annual_ratios(sym), ratios.quarterly_table(sym), ratios.growth_summary(sym)


@st.cache_data(ttl=600)
def peers():
    return ratios.peer_table()


def show_answer(res: dict):
    st.markdown(res["answer"])
    if res.get("unverified_numbers"):
        st.warning(f"Numbers not found in the retrieved sources — check before using: {res['unverified_numbers']}")
    if res.get("unknown_citations"):
        st.warning(f"Answer cites unknown source ids: {res['unknown_citations']}")
    if res.get("sources"):
        with st.expander(f"Sources ({len(res['sources'])})"):
            for sid, label in res["sources"]:
                st.markdown(f"**[{sid}]** {label}")
    if res.get("tool_log"):
        with st.expander("Tools used"):
            st.json(res["tool_log"])


st.title(f"{INFO['short']} ({SYM}) — AI research assistant")
tab_dash, tab_peers, tab_ask, tab_news, tab_report = st.tabs(
    ["📊 Dashboard", "🏁 Peers", "💬 Ask", "📰 Announcements & News", "📄 Report"])

# ---------------- dashboard ----------------
with tab_dash:
    t = prices_with_indicators(SYM)
    ar, q, growth = fundamentals(SYM)
    val = ratios.valuation_now(SYM)
    if t.empty:
        st.info("No prices yet — run `python scripts/01_fetch_prices.py`.")
    else:
        snap = technicals.snapshot(SYM)
        c = st.columns(6)
        c[0].metric("Close (₹)", f"{snap['close (₹)']:,.2f}", f"{snap.get('return 1M %') or 0:+.2f}% 1M")
        c[1].metric("1Y return", f"{snap.get('return 1Y %') or 0:+.2f}%")
        c[2].metric("52w high / low", f"{snap['52w high (₹)']:,.0f} / {snap['52w low (₹)']:,.0f}")
        c[3].metric("P/E", f"{val.get('P/E (TTM)', val.get('P/E (last FY)', '—'))}")
        c[4].metric("RSI 14", "—" if snap["RSI14"] is None else f"{snap['RSI14']:.1f}", snap["signals"]["RSI zone"], delta_color="off")
        c[5].metric("Beta vs Nifty", f"{snap.get('beta vs Nifty 50 (1Y)', '—')}")
        st.caption(f"Prices: {snap.get('source')} · last date {snap['date']} · "
                   + " · ".join(f"{k}: {v}" for k, v in snap["signals"].items()))
        years = st.slider("Chart window (years)", 1, 7, 2)
        w = t[t.index >= t.index[-1] - pd.DateOffset(years=years)]
        st.subheader("Price with SMA 50 / 200")
        st.line_chart(w[["close", "sma50", "sma200"]])
        left, right = st.columns(2)
        with left:
            st.subheader("RSI 14")
            st.line_chart(w[["rsi14"]])
        with right:
            st.subheader("MACD")
            st.line_chart(w[["macd", "macd_signal"]])
        if "deliv_per" in w and w["deliv_per"].notna().any():
            st.subheader("Delivery % (20-day average)")
            st.line_chart(w["deliv_per"].rolling(20).mean())
    st.divider()
    if ar.empty:
        st.info("No financials yet — run `python scripts/02a_load_yfinance.py` and `python scripts/02b_load_xbrl.py --fetch`.")
    else:
        if "Financial" in str(INFO.get("industry", "")):
            st.info("Financial-services company: sales-based margins and debt ratios are less meaningful for banks and NBFCs.")
        st.caption(f"Financial statements source: {ratios.fin_source(SYM)}")
        st.subheader("Valuation (latest price)")
        st.dataframe(pd.DataFrame({"value": [str(v) for v in val.values()]}, index=list(val.keys())), width="stretch")
        st.subheader("Annual ratios (₹ crore / %)")
        st.dataframe(ar.tail(10), width="stretch")
        st.write(growth)
        left, right = st.columns(2)
        with left:
            st.subheader("Annual sales and net profit")
            st.bar_chart(ar[["Sales", "Net profit"]].tail(10))
        with right:
            st.subheader("Margins and returns (%)")
            st.line_chart(ar[["OPM %", "NPM %", "ROE %", "ROCE %"]].tail(10))
        st.subheader("Quarterly results (₹ crore)")
        st.dataframe(q.tail(8), width="stretch")

# ---------------- peers ----------------
with tab_peers:
    p = peers()
    if p.empty:
        st.info("Load prices and financials first.")
    else:
        inds = ["All"] + sorted(p["industry"].dropna().unique().tolist())
        own = INFO.get("industry", "All")
        ind = st.selectbox("Industry", inds, index=inds.index(own) if own in inds else 0)
        view = p if ind == "All" else p[p["industry"] == ind]
        metric_cols = [c for c in view.columns if c not in ("symbol", "company", "industry", "latest FY", "note")]
        metric = st.selectbox("Chart metric", metric_cols, index=metric_cols.index("ROE %") if "ROE %" in metric_cols else 0)
        st.dataframe(view.set_index("symbol"), width="stretch")
        chart = view.set_index("company")[[metric]].dropna().sort_values(metric)
        if not chart.empty:
            st.bar_chart(chart)
        st.caption("Computed from each company's financial statements and NSE prices. Banks/NBFCs: read OPM and debt/equity with care.")

# ---------------- chatbot ----------------
with tab_ask:
    st.caption(f'Try: "Why did {INFO["short"]}\'s profit decline last quarter?" · "What are the major risks?" · '
               '"Which IT company has the highest ROE?" · "Compare HDFC Bank and ICICI Bank on P/B and ROE"')
    if "chat" not in st.session_state:
        st.session_state.chat = []
    for m in st.session_state.chat:
        with st.chat_message(m["role"]):
            if m["role"] == "assistant":
                show_answer(m["res"])
            else:
                st.markdown(m["content"])
    if question := st.chat_input(f"Ask about {INFO['short']} or any {UNIVERSE_NAME} company…"):
        st.session_state.chat.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("Researching…"):
                history = [{"role": m["role"], "content": m["content"] if m["role"] == "user" else m["res"]["answer"]}
                           for m in st.session_state.chat[-7:-1]]
                try:
                    res = get_agent(base_url, api_key, model).ask(question, history=history, company=SYM)
                except Exception as ex:
                    tb = traceback.format_exc()[-2500:]
                    if api_key:
                        tb = tb.replace(api_key, "•••")
                    res = {"answer": f"LLM call failed: {str(ex).replace(api_key, '•••') if api_key else ex}\n\n```\n{tb}\n```"}
            show_answer(res)
        st.session_state.chat.append({"role": "assistant", "res": res})

# ---------------- announcements & news ----------------
with tab_news:
    left, right = st.columns(2)
    with left:
        st.subheader("Corporate announcements")
        if table_exists("announcements"):
            a = read_sql("select date, subject, url from announcements where symbol = ? order by date desc limit 100", (SYM,))
            st.dataframe(a, width="stretch", hide_index=True, column_config={"url": st.column_config.LinkColumn("filing")})
        else:
            st.info("Run `python scripts/03_fetch_announcements.py`.")
    with right:
        st.subheader("News")
        if table_exists("news"):
            nw = read_sql("select published, title, source, link from news where symbol = ? order by published desc limit 100", (SYM,))
            st.dataframe(nw, width="stretch", hide_index=True, column_config={"link": st.column_config.LinkColumn("link")})
        else:
            st.info("Run `python scripts/04_fetch_news.py`.")
    days = st.slider("Summarise the last N days", 30, 365, 90)
    if st.button("Summarise announcements and news"):
        with st.spinner("Summarising…"):
            try:
                show_answer(get_agent(base_url, api_key, model).ask(
                    f"Summarise {INFO['short']} ({SYM})'s corporate announcements and news from the last {days} days. "
                    "Group by theme (results, dividends/buybacks, deals/acquisitions, management, legal/regulatory, other), "
                    "most important first, with dates.", company=SYM))
            except Exception as ex:
                st.error(f"LLM call failed: {ex}")

# ---------------- report ----------------
with tab_report:
    st.write(f"Structured research report for **{INFO['short']} ({SYM})**: snapshot, financials, technicals, latest "
             "quarter, profit drivers, outlook, risks, peer comparison and recent news — every section with sources.")
    if st.button("Generate report", type="primary"):
        from src.report import build_report, to_html

        box = st.empty()
        try:
            md = build_report(get_agent(base_url, api_key, model), SYM, progress=lambda s: box.info(s))
            box.empty()
            st.session_state[f"report_{SYM}"] = md
            stamp = pd.Timestamp.today().strftime("%Y%m%d")
            (REPORT_DIR / f"{SYM}_report_{stamp}.md").write_text(md, encoding="utf-8")
            (REPORT_DIR / f"{SYM}_report_{stamp}.html").write_text(to_html(md), encoding="utf-8")
        except Exception as ex:
            box.error(f"Report failed: {ex}")
    if md := st.session_state.get(f"report_{SYM}"):
        from src.report import to_html

        c1, c2 = st.columns(2)
        c1.download_button("Download Markdown", md, f"{SYM}_report.md")
        c2.download_button("Download HTML (open and print to PDF)", to_html(md), f"{SYM}_report.html", mime="text/html")
        st.markdown(md)
