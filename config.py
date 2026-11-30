"""Central settings for the Nifty 50 research assistant.

The list of companies is not hard-coded: scripts/00_universe.py downloads the current Nifty 50 constituents
(they change twice a year) into the `companies` table. Everything else is keyed by NSE symbol.
"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def _load_env_file(path: Path) -> None:
    """Read KEY=value lines from .env into the environment (values already set in the shell win)."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_env_file(ROOT / ".env")

UNIVERSE_NAME = "NIFTY 50"
UNIVERSE_CSV_URL = "https://niftyindices.com/IndexConstituent/ind_nifty50list.csv"
DEFAULT_SYMBOL = os.getenv("DEFAULT_SYMBOL", "INFY")       # company selected when the app opens

# Nifty 50 companies that are also listed in the US file a 20-F (annual report with risk factors) on SEC EDGAR.
# NSE symbol → US ticker. Only those currently in the index are used.
ADR_TICKERS = {"INFY": "INFY", "HDFCBANK": "HDB", "ICICIBANK": "IBN", "DRREDDY": "RDY", "WIPRO": "WIT"}

# Short names people actually use (added to the automatic aliases from the company name).
EXTRA_ALIASES = {
    "TCS": ["Tata Consultancy", "TCS"], "LT": ["Larsen", "L&T"], "M&M": ["Mahindra & Mahindra", "M&M"],
    "HDFCBANK": ["HDFC Bank"], "ICICIBANK": ["ICICI Bank"], "SBIN": ["SBI", "State Bank of India"],
    "KOTAKBANK": ["Kotak"], "AXISBANK": ["Axis Bank"], "BAJFINANCE": ["Bajaj Finance"], "BAJAJFINSV": ["Bajaj Finserv"],
    "BHARTIARTL": ["Airtel", "Bharti Airtel"], "HINDUNILVR": ["HUL", "Hindustan Unilever"], "ITC": ["ITC"],
    "RELIANCE": ["Reliance Industries", "RIL"], "MARUTI": ["Maruti"], "SUNPHARMA": ["Sun Pharma"],
    "ULTRACEMCO": ["UltraTech"], "NTPC": ["NTPC"], "ONGC": ["ONGC"], "INFY": ["Infosys", "INFY"],
    "HCLTECH": ["HCLTech", "HCL Tech"], "TECHM": ["Tech Mahindra"], "ADANIENT": ["Adani Enterprises"],
    "ADANIPORTS": ["Adani Ports"], "COALINDIA": ["Coal India"], "POWERGRID": ["Power Grid"], "ETERNAL": ["Eternal", "Zomato"],
    "INDIGO": ["IndiGo", "InterGlobe"], "BEL": ["Bharat Electronics"], "JIOFIN": ["Jio Financial"], "BSE": ["BSE Ltd"],
}

DATA_DIR = ROOT / "data"
DOC_DIR = DATA_DIR / "docs"                     # data/docs/<SYMBOL>/<type>_<period>.pdf|.htm
XBRL_DIR = DATA_DIR / "xbrl"                    # data/xbrl/<SYMBOL>/*.xml|.html
SCREENER_DIR = DATA_DIR / "screener"            # optional: data/screener/<SYMBOL>.xlsx
INDEX_DIR = DATA_DIR / "index"
DB_PATH = DATA_DIR / "research.db"
REPORT_DIR = DATA_DIR / "reports"

PRICE_START = "2019-01-01"
INDEX_YAHOO = "^NSEI"                            # Nifty 50 index, for beta
DOC_QUARTERS = int(os.getenv("DOC_QUARTERS", "4"))   # quarters of results/transcripts/presentations per company
DOC_ANNUAL_REPORTS = int(os.getenv("DOC_ANNUAL_REPORTS", "1"))

# Source priority when the same figure comes from several places (first wins).
FIN_SOURCE_PRIORITY = ["NSE XBRL", "Screener.in", "Yahoo Finance"]

SEC_USER_AGENT = os.getenv("SEC_USER_AGENT", "")

EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")
CHUNK_WORDS = 250
CHUNK_OVERLAP = 40

# Live data (src/live.py): prices, announcements and news are fetched from the APIs when a company is asked about.
LIVE_DATA = os.getenv("LIVE_DATA", "1") not in ("0", "false", "no")
LIVE_TTL_MIN = float(os.getenv("LIVE_TTL_MIN", "15"))       # refresh a company at most once per 15 minutes
LIVE_TIMEOUT_S = float(os.getenv("LIVE_TIMEOUT_S", "25"))   # give up on a slow API after 25 s and use the stored copy

LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1")
LLM_API_KEY = os.getenv("LLM_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-5-nano")

# Multimodal indexing (scripts/06_build_index.py): tables, OCR of scanned pages, and chart/slide descriptions.
# The vision step calls an image-capable model (OpenAI gpt-5-nano accepts images; Groq gpt-oss does not).
VISION_BASE_URL = os.getenv("VISION_BASE_URL", LLM_BASE_URL)
VISION_API_KEY = os.getenv("VISION_API_KEY", LLM_API_KEY)
VISION_MODEL = os.getenv("VISION_MODEL", LLM_MODEL)
VISION_DOC_TYPES = [x.strip() for x in os.getenv("VISION_DOC_TYPES", "presentation").split(",") if x.strip()]
VISION_MAX_PAGES = int(os.getenv("VISION_MAX_PAGES", "40"))   # per document, to cap API cost
OCR_LANG = os.getenv("OCR_LANG", "eng")
INDEX_WORKERS = int(os.getenv("INDEX_WORKERS", "0"))           # 0 = one per CPU core minus one

for _d in (DATA_DIR, DOC_DIR, XBRL_DIR, SCREENER_DIR, INDEX_DIR, REPORT_DIR):
    _d.mkdir(parents=True, exist_ok=True)
