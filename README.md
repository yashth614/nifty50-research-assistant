# Nifty 50 AI Stock Research Assistant (Project 3 POC)

[![Open the live app](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://nifty50-research-assistant-peizc8p9xrzjhdxcedimde.streamlit.app)

**Live app:** https://nifty50-research-assistant-peizc8p9xrzjhdxcedimde.streamlit.app (password protected — ask the author for access)

An LLM + RAG research assistant for **all Nifty 50 companies**, with a **chatbot**, a **research dashboard**,
a **peer-comparison** view and **report generation**. Numbers come from structured data and are computed in Python;
explanations come from each company's own filings; every answer cites its sources, and numbers that aren't in the
sources are flagged.

## How it works

```
Question ─► LLM (function calling, knows the selected company) ─► tools ─► answer with [S#] citations ─► number check
                 │
                 ├─ list_companies        Nifty 50 list (symbols, industries)
                 ├─ get_financials        NSE XBRL > Screener.in > Yahoo Finance → SQLite (₹ crore)
                 ├─ get_ratios            ROE, ROCE, margins, EPS, growth, P/E, P/B … computed in Python
                 ├─ explain_profit_change line-by-line profit bridge between two periods
                 ├─ get_technicals        NSE bhavcopy (split/bonus adjusted) → SMA, RSI, MACD, beta, delivery %
                 ├─ compare_companies     peer table across the 50 (filter by industry, sort, top N)
                 ├─ search_documents      BM25+ + embeddings (RRF) over every company's filings, filter by company/type/period
                 ├─ get_announcements     NSE corporate announcements
                 └─ get_news              Google News + market RSS feeds
```

| Requirement | Where |
|---|---|
| 1. LLM + RAG | `src/llm.py`, `src/retrieval.py`, `src/tools.py` |
| 2. Financial statements, annual reports, quarterly results | `scripts/02a/02b/02c`, `src/xbrl.py`, `src/ratios.py`, documents in `data/docs/<SYMBOL>/` |
| 3. Fundamental and valuation ratios | `src/ratios.py` (`annual_ratios`, `valuation_now`, `peer_table`) |
| 4. Technical indicators and price trends | `scripts/01_fetch_prices.py`, `src/technicals.py` |
| 5. Announcements and news | `scripts/03_fetch_announcements.py`, `scripts/04_fetch_news.py` |
| 6. Research report with source references | `src/report.py` (Report tab) — includes a peer-comparison section |
| 7. Natural-language questions | Ask tab — single company, comparisons and rankings |

## Data sources

| Data | Source | Script |
|---|---|---|
| Company list | Official Nifty 50 constituents CSV (niftyindices.com) — it changes twice a year | `00_universe.py` |
| Daily prices + delivery % | NSE bhavcopy via `nselib` (Yahoo fallback); splits/bonuses adjusted from a `splits` table | `01_fetch_prices.py` |
| Financial statements (all 50, ~5 years) | Yahoo Finance via `yfinance` | `02a_load_yfinance.py` |
| Official Ind AS results (₹) | NSE XBRL filings — highest priority | `02b_load_xbrl.py --fetch` |
| 10-year history (optional, any companies) | Screener.in Excel exports → `data/screener/<SYMBOL>.xlsx` | `02c_load_screener.py` |
| Announcements | NSE corporate-announcements API (or NSE CSV per company) | `03_fetch_announcements.py` |
| News | Google News per company + ET / Moneycontrol / Mint RSS | `04_fetch_news.py` |
| Documents for RAG | Attachments of NSE announcements (results, press releases, investor presentations, earnings-call transcripts — last 4 quarters) + latest annual report | `05_download_documents.py` |
| Form 20-F risk factors (US-listed: Infosys, HDFC Bank, ICICI Bank, Dr. Reddy's…) | SEC EDGAR | `05b_download_sec_20f.py` |
| Evaluation | IndFin-Bench (questions on these companies, incl. multi-company) + your own | `07_get_indfin.py` |

## Setup (macOS; Python 3.10+)

```bash
cd nifty50_research_assistant
conda create -n nifty python=3.11 -y && conda activate nifty
pip install -r requirements.txt
cp .env.example .env && open -e .env      # LLM key, SEC_USER_AGENT (name + email)
python scripts/00_check_llm.py            # → "Tool call: OK"
```

## Load the data — in this order (first run ≈ 1–2 hours, mostly downloads)

```bash
python scripts/00_universe.py                    # the 50 companies                       (< 1 min)
python scripts/01_fetch_prices.py                # NSE prices for all 50                  (~15–25 min; --yahoo for ~1 min)
python scripts/02a_load_yfinance.py              # statements for all 50                  (~3–5 min)
python scripts/02b_load_xbrl.py --fetch          # official NSE XBRL where available       (~5–10 min)
python scripts/03_fetch_announcements.py         # last 400 days of announcements          (~2–4 min)
python scripts/04_fetch_news.py                  # news                                    (~2 min; run daily)
python scripts/05_download_documents.py          # results/transcripts/presentations + AR (~30–60 min, ~1 GB)
python scripts/05b_download_sec_20f.py           # optional: 20-F for US-listed companies  (~2 min)
python scripts/06_build_index.py                 # index all documents                     (~10–20 min; --no-embed ~2 min)
streamlit run app.py
```

Every script accepts symbols to work on a few companies only, e.g. `python scripts/05_download_documents.py INFY TCS`.
Later runs are incremental where possible (prices only fetch new days; documents already downloaded are skipped).
Rebuild the index (`06`) after adding documents.

**If NSE blocks a script** (0 announcements / 0 XBRL links for most companies): open the NSE page in your browser
and save the files by hand — announcements CSV → `data/announcements/<SYMBOL>.csv`, XBRL files → `data/xbrl/`
(each file names its company, so they are sorted automatically), documents → `data/docs/<SYMBOL>/` named like
`concall_Q2FY27.pdf`, `results_Q2FY27.pdf`, `annual_report_FY26.pdf`.

## Multimodal indexing: tables, scanned pages, charts

Plain PDF text extraction loses tables (numbers lose their row and column), scanned pages (no text layer) and charts or slide layouts (images and vector drawings). `scripts/06_build_index.py` now adds three kinds of chunks, each cited with its own location:

| Kind | How | Location in citations | Cost |
|---|---|---|---|
| `table` | PyMuPDF `find_tables()` on number-heavy pages, stored as a Markdown table | `p.12 table 1` | free |
| `ocr` | Pages with no text layer are read by Tesseract (`brew install tesseract`); without it, by the vision model when `--vision` is on | `p.5 OCR` | free with Tesseract |
| `visual` | Pages with images or drawings are rendered to PNG and described by an image-capable LLM (numbers, labels, trends) | `p.7 visual` | API calls, only with `--vision` |

```zsh
python scripts/06_build_index.py                      # text + tables + OCR (free)
python scripts/06_build_index.py --vision INFY TCS    # add chart/slide descriptions for two companies, keep the rest
python scripts/06_build_index.py --vision             # all companies (try a few first to see the cost)
```

Indexing uses every CPU core but one. If a rebuild covered only some companies, `python scripts/06c_merge_index.py` takes the other companies back from the last uploaded index (`deploy_data/index`). A full rebuild refuses to run when it would drop companies that have no PDFs in `data/docs`.

The vision step uses `VISION_MODEL` (default: your `LLM_MODEL`; it must accept images — OpenAI `gpt-5-nano` does, Groq `gpt-oss` does not), only for `VISION_DOC_TYPES` (default `presentation`), at most `VISION_MAX_PAGES` pages per document (default 40). Every description is cached in `data/index/vision_cache.jsonl`, so later rebuilds — with or without `--vision` — reuse it at no cost. After rebuilding, run `scripts/08_prepare_deploy.py --upload …` to update the live app.

## The app

- **Sidebar** — pick a company; LLM settings with a connection test; data coverage (e.g. "Prices: 50/50").
- **Dashboard** — price with SMA 50/200, RSI, MACD, delivery %, valuation, annual ratios, quarterly results.
- **Peers** — all 50 (or one industry) side by side: market cap, P/E, P/B, yield, growth, margins, ROE, ROCE,
  debt/equity, 1-year return, RSI, beta; chart any metric.
- **Ask** — *"Why did Infosys's profit decline last quarter?"*, *"What are HDFC Bank's major risks?"*,
  *"Which IT company has the highest ROE?"*, *"Compare TCS and Infosys on margins and valuation"*.
  "This company" means the one selected in the sidebar.
- **Announcements & News** — for the selected company, with an LLM summary.
- **Report** — one click per company; Markdown + HTML (print to PDF), saved in `data/reports/`.

## Live data (hybrid mode)

Prices, NSE announcements and news are fetched from the APIs when you pick a company or ask about one; documents stay in the local search index.

- `src/live.py` downloads only what is missing since the last stored row (one NSE bhavcopy call, Yahoo as backup; NSE announcements API; Google News RSS) and merges it into `data/research.db`, so the dashboard, ratios, peer table and chatbot all use the fresh rows.
- Each company is re-checked at most once every 15 minutes. The sidebar's **🔄 Update now** button forces a check.
- If an API fails or takes longer than 25 seconds, the stored copy is used. The sidebar shows ⚠️ with the reason, and the chatbot's source labels say `live, checked 14:32` or `stored copy — live update failed: …`.
- Settings in `.env`: `LIVE_DATA=0` switches live fetching off (for example offline); `LIVE_TTL_MIN` and `LIVE_TIMEOUT_S` change the re-check interval and time limit.
- The `scripts/01`, `03` and `04` downloads are still useful for loading all 50 companies at once.

## Deploy on Streamlit Community Cloud (free)

The GitHub repo holds only the code. The data the app needs (`research.db` and the search index, about 400 MB) goes to a private Hugging Face dataset, and the deployed app downloads it the first time it starts (`src/bootstrap.py`). The 3.2 GB of PDFs are not needed online.

1. **Upload the data** (one time, and again whenever you refresh it):
   ```zsh
   pip install -U huggingface_hub
   hf auth login                     # paste a Hugging Face token with WRITE access
   python scripts/08_prepare_deploy.py --upload YOURNAME/nifty50-research-data
   ```
2. **Put the code on GitHub** (a private repo is fine). `.gitignore` keeps `data/`, `.env` and secrets out.
3. **Create the app** at share.streamlit.io → *Create app* → your repo, branch `main`, file `app.py`. Under *Advanced settings* pick Python 3.11 or 3.12 and paste the secrets:
   ```toml
   LLM_BASE_URL = "https://api.openai.com/v1"
   LLM_API_KEY = "sk-..."
   LLM_MODEL = "gpt-5-nano"
   DATA_REPO = "YOURNAME/nifty50-research-data"
   HF_TOKEN = "hf_..."               # a READ token
   APP_PASSWORD = "choose-one"       # optional; recommended for a public link
   ```
4. The first build installs PyTorch and takes several minutes; the first visit then downloads the data (1–2 minutes).

Notes: the app sleeps after 12 hours without visitors and wakes on the next visit (the data is downloaded again then). Data added by live refreshes on the server is lost on restart; refresh the data locally and rerun step 1 to update it. NSE may refuse requests from cloud servers, so live prices then come from Yahoo and announcements from the uploaded copy.

## Evaluate

1. `python scripts/07_get_indfin.py` — IndFin-Bench questions about our companies (CC BY-NC 4.0: evaluation only).
2. Fill `gold` answers in `eval/questions.jsonl` (includes comparison questions); aim for 30+.
3. `python eval/run_eval.py` → `eval/results.csv`: LLM alone vs with tools, auto-scored for numeric answers.

## Design choices and limits

- **Source priority per period**: NSE XBRL > Screener.in > Yahoo Finance. A period's numbers come from one source
  where possible; gaps are filled from the next. Citations name the sources used.
- **Yahoo statements** are re-labelled by Yahoo; "other income" may be missing for some companies, which slightly
  changes operating profit. XBRL replaces them wherever available.
- **Banks/NBFCs** (≈ a quarter of the index): sales-based margins and debt/equity don't fit their accounts; the app
  says so, and the chatbot is told to focus on profit, ROE, P/B and the filings. NIM/GNPA are not computed.
- **Split/bonus adjustment** uses Yahoo's split history, or NSE's adjusted previous close on the ex-date.
- **Documents**: last 4 quarters + latest annual report per company (change `DOC_QUARTERS`, `DOC_ANNUAL_REPORTS`
  in `.env`). Document type and quarter are inferred from announcement text, so a few may be mislabelled.
- **Search**: BM25+ (not classic BM25, whose word weights go negative in small per-company corpora) + embeddings,
  fused with Reciprocal Rank Fusion; a keyword index is built per company on first use.
- `nselib`, `yfinance` and NSE's website API are unofficial; if they change, use the manual fallbacks above.
- Research tool, not investment advice.
