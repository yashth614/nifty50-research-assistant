"""Step 5b (optional) — SEC EDGAR filings for the Nifty 50 companies that are also listed in the US
(e.g. Infosys, HDFC Bank, ICICI Bank, Dr. Reddy's — config.ADR_TICKERS, only those currently in the index).

By default it saves each company's last 3 Form 20-F annual reports (business, Item 3.D risk factors, MD&A) as
data/docs/<SYMBOL>/annual_report_FY26_20F.htm. Quarterly documents already come from NSE (step 5); add --with-6k
to also save the SEC copies of results press releases, fact sheets and transcripts.

Run:  python scripts/05b_download_sec_20f.py [--with-6k]
Needs SEC_USER_AGENT (your name and email) in .env — SEC's fair-access policy.
"""
import json
import re
import sys
import time
import urllib.request
from html import unescape
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import DOC_DIR, SEC_USER_AGENT  # noqa: E402
from src import universe  # noqa: E402
from src.periods import fy_label, q_label  # noqa: E402

SUBMISSIONS = "https://data.sec.gov/submissions/CIK{cik:0>10}.json"
ARCHIVE = "https://www.sec.gov/Archives/edgar/data/{cik}/{acc}"
TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"

# Exhibit description (upper-cased) → our document type. First match wins.
EXHIBIT_RULES = [
    ("TRANSCRIPT OF EARNINGS CALL", "concall"),
    ("EARNINGS CALL", "concall"),
    ("TRANSCRIPT OF PRESS CONFERENCE", "press_conference"),
    ("PRESS CONFERENCE", "press_conference"),
    ("FACT SHEET", "presentation"),
    ("FACT-SHEET", "presentation"),
    ("IFRS INR PRESS RELEASE", "press_release"),
    ("INR PRESS RELEASE", "press_release"),
    ("IND AS CONDENSED CONSOLIDATED", "results"),
    ("INDAS CONDENSED CONSOLIDATED", "results"),
    ("IND AS CONSOLIDATED", "results"),
]
QUARTER_ENDS = {(3, 31), (6, 30), (9, 30), (12, 31)}


def get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": SEC_USER_AGENT, "Accept-Encoding": "identity"})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                data = r.read()
            time.sleep(0.25)                   # SEC allows ~10 requests/second; stay well below
            return data
        except Exception as ex:
            if attempt == 2:
                raise
            print(f"    retry ({ex})")
            time.sleep(3)
    return b""


def recent_filings(cik: str) -> pd.DataFrame:
    sub = json.loads(get(SUBMISSIONS.format(cik=cik)))
    r = sub["filings"]["recent"]
    df = pd.DataFrame({k: r[k] for k in ("accessionNumber", "filingDate", "reportDate", "form", "primaryDocument")})
    df["filingDate"] = pd.to_datetime(df["filingDate"])
    df["reportDate"] = pd.to_datetime(df["reportDate"], errors="coerce")
    return df


def _cells(row_html: str) -> list[str]:
    return [re.sub(r"\s+", " ", unescape(re.sub(r"<[^>]+>", " ", c))).strip()
            for c in re.findall(r"<td[^>]*>(.*?)</td>", row_html, flags=re.S | re.I)]


def filing_documents(cik: str, acc: str) -> list[dict]:
    """Rows of the filing's index page: description, file name, type."""
    acc_nodash = acc.replace("-", "")
    html = get(f"{ARCHIVE.format(cik=cik, acc=acc_nodash)}/{acc}-index.htm").decode("utf-8", "ignore")
    docs = []
    for row in re.findall(r"<tr[^>]*>(.*?)</tr>", html, flags=re.S | re.I):
        cells = _cells(row)
        href = re.search(r'href="([^"]+)"', row, flags=re.I)
        if len(cells) >= 4 and href and href.group(1).lower().endswith((".htm", ".html", ".pdf", ".txt")):
            url = href.group(1)
            if url.startswith("/"):
                url = "https://www.sec.gov" + url
            url = url.replace("/ix?doc=", "")  # inline-XBRL viewer link → raw document
            docs.append({"description": cells[1], "file": cells[2], "type": cells[3], "url": url})
    return docs


def classify(description: str) -> str | None:
    d = description.upper()
    hit = next((t for key, t in EXHIBIT_RULES if key in d), None)
    if hit:
        return hit
    ind_as = any(k in d for k in ("IND AS", "INDAS", "IND-AS"))
    if ind_as and ("CONSOLIDATED" in d or "SUBSIDIARIES" in d) and "STANDALONE" not in d:
        return "results"
    return None


def save(dest: Path, url: str, manifest: dict) -> str:
    if dest.exists() and dest.stat().st_size > 5_000:
        manifest[dest.name] = url
        return "skip (already downloaded)"
    data = get(url)
    if len(data) < 2_000:
        return f"too small ({len(data)} bytes)"
    dest.write_bytes(data)
    manifest[dest.name] = url
    return f"OK ({len(data) / 1e6:.2f} MB)"


def ciks() -> dict:
    """US ticker → 10-digit-less CIK, from SEC's public ticker list."""
    data = json.loads(get(TICKERS_URL))
    return {v["ticker"].upper(): str(v["cik_str"]) for v in data.values()}


def main():
    with_6k = "--with-6k" in sys.argv
    if not re.search(r"\S+@\S+\.\S+", SEC_USER_AGENT):
        sys.exit("Set SEC_USER_AGENT in .env to your name and email, e.g.  SEC_USER_AGENT=Yash Thakkar yash@example.com")
    comp = universe.companies()
    adr = comp[comp["adr"].fillna("") != ""]
    if adr.empty:
        sys.exit("No US-listed companies in the current list.")
    lookup = ciks()
    for r in adr.itertuples():
        cik = lookup.get(r.adr.upper())
        if not cik:
            print(f"{r.symbol}: US ticker {r.adr} not found on SEC")
            continue
        folder = DOC_DIR / r.symbol
        folder.mkdir(parents=True, exist_ok=True)
        mpath = folder / "manifest.json"
        manifest = json.loads(mpath.read_text()) if mpath.exists() else {}
        f = recent_filings(cik)
        for row in f[f["form"] == "20-F"].sort_values("reportDate", ascending=False).head(3).itertuples():
            url = f"{ARCHIVE.format(cik=cik, acc=row.accessionNumber.replace('-', ''))}/{row.primaryDocument}"
            name = f"annual_report_{fy_label(row.reportDate)}_20F{Path(row.primaryDocument).suffix.lower() or '.htm'}"
            print(f"  {r.symbol} {name}: {save(folder / name, url, manifest)}")
        if with_6k:
            six_k = f[(f["form"] == "6-K") & f["reportDate"].notna()].copy()
            six_k = six_k[[(d.month, d.day) in QUARTER_ENDS for d in six_k["reportDate"]]]
            six_k = six_k[(six_k["filingDate"] - six_k["reportDate"]).dt.days.between(0, 75)]
            for qend in sorted(six_k["reportDate"].unique(), reverse=True)[:4]:
                label, have = q_label(qend), {}
                for row in six_k[six_k["reportDate"] == qend].itertuples():
                    try:
                        for d in filing_documents(cik, row.accessionNumber):
                            t = classify(d["description"])
                            if t and t not in have:
                                have[t] = d
                    except Exception as ex:
                        print(f"  {r.symbol} {label}: {ex}")
                for t, d in have.items():
                    name = f"{t}_{label}_sec{Path(d['url']).suffix.lower() or '.htm'}"
                    print(f"  {r.symbol} {name}: {save(folder / name, d['url'], manifest)}")
        mpath.write_text(json.dumps(manifest, indent=1))
    print("Next: python scripts/06_build_index.py")


if __name__ == "__main__":
    main()
