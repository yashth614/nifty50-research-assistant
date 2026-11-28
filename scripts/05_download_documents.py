"""Step 5 — documents for RAG, for every company: results, investor presentations, earnings-call transcripts
(from the attachments of NSE announcements, step 3) and the latest annual report (NSE annual-reports list).

Run:  python scripts/05_download_documents.py             (all companies; first run ~30–60 min, ~1 GB)
      python scripts/05_download_documents.py INFY TCS    (only these)
Settings: DOC_QUARTERS (default 4) and DOC_ANNUAL_REPORTS (default 1) in .env.

Saved as data/docs/<SYMBOL>/<type>_<period>.pdf, e.g. data/docs/TCS/concall_Q2FY27.pdf, plus manifest.json
(file → source URL, used for clickable citations). Annual reports that NSE ships as .zip are unpacked.
You can add any PDF by hand with the same naming and re-run scripts/06_build_index.py.
"""
import io
import json
import re
import sys
import zipfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import DOC_ANNUAL_REPORTS, DOC_DIR, DOC_QUARTERS  # noqa: E402
from src import universe  # noqa: E402
from src.db import read_sql, table_exists  # noqa: E402
from src.nse import NSEClient  # noqa: E402
from src.periods import q_label  # noqa: E402

SKIP = re.compile(r"intimation|schedule of|audio|recording|newspaper|trading window|record date|"
                  r"loss of share|duplicate share|certificate|closure|postal ballot|scrutinizer", re.I)
RULES = [  # (document type, pattern on subject + details), first match wins
    ("concall", re.compile(r"transcript", re.I)),
    ("presentation", re.compile(r"investor presentation|analyst presentation|earnings presentation|"
                                r"presentation.*(result|earning|investor|analyst)", re.I)),
    ("press_release", re.compile(r"press release.*(result|financial|quarter)|(result|financial|quarter).*press release", re.I)),
    ("results", re.compile(r"financial result|outcome of board meeting.*result|^results?\b", re.I)),
]


def classify(subject: str, details: str) -> str | None:
    text = f"{subject} {details}"
    if SKIP.search(text):
        return None
    return next((t for t, rx in RULES if rx.search(text)), None)


def period_of(filed: pd.Timestamp) -> str:
    """Results for a quarter are filed 2–8 weeks after it ends, so step back ~45 days."""
    return q_label(filed - pd.Timedelta(days=45))


def pick_documents(ann: pd.DataFrame) -> list[tuple[str, str, str]]:
    """(file name, url, subject) for the last DOC_QUARTERS quarters, one file per type and quarter."""
    ann = ann[ann["url"].str.lower().str.contains(r"\.pdf|\.zip", regex=True)].copy()
    ann["type"] = [classify(s, d) for s, d in zip(ann["subject"], ann["details"])]
    ann = ann.dropna(subset=["type"])
    if ann.empty:
        return []
    ann["filed"] = pd.to_datetime(ann["date"], errors="coerce")
    ann["period"] = ann["filed"].map(period_of)
    keep_periods = sorted(ann["period"].unique(), key=lambda p: (p[-2:], p[1]), reverse=True)[:DOC_QUARTERS]
    ann = ann[ann["period"].isin(keep_periods)].sort_values("filed")      # later filing wins (corrections)
    chosen = ann.drop_duplicates(["type", "period"], keep="last")
    return [(f"{r.type}_{r.period}.pdf", r.url, r.subject) for r in chosen.itertuples()]


def annual_report_links(nse: NSEClient, sym: str) -> list[tuple[str, str]]:
    data = nse.json("/api/annual-reports", {"index": "equities", "symbol": sym})
    recs = data.get("data", data) if isinstance(data, dict) else data or []
    out = []
    for rec in recs if isinstance(recs, list) else []:
        url = next((str(v) for v in rec.values() if isinstance(v, str) and v.lower().endswith((".pdf", ".zip"))), None)
        to_year = next((rec.get(k) for k in ("toYr", "toYear", "to_yr") if rec.get(k)), None)
        if not to_year and url:
            years = re.findall(r"20\d{2}", url)
            to_year = max(years) if years else None
        if url and to_year:
            out.append((f"annual_report_FY{int(str(to_year)[-2:]):02d}.pdf", url))
    out = sorted(set(out), key=lambda x: x[0], reverse=True)
    return out[:DOC_ANNUAL_REPORTS]


def save(nse: NSEClient, url: str, dest: Path) -> str:
    if dest.exists() and dest.stat().st_size > 10_000:
        return "skip"
    data = nse.download(url)
    if not data:
        return "failed"
    if data[:2] == b"PK":                                   # a zip: keep the largest PDF inside
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            pdfs = [n for n in z.namelist() if n.lower().endswith(".pdf")]
            if not pdfs:
                return "zip without PDF"
            data = z.read(max(pdfs, key=lambda n: z.getinfo(n).file_size))
    if not data.startswith(b"%PDF"):
        return "not a PDF"
    dest.write_bytes(data)
    return f"{len(data) / 1e6:.1f} MB"


def main():
    if not table_exists("announcements"):
        sys.exit("Run scripts/03_fetch_announcements.py first (documents come from announcement attachments).")
    comp = universe.companies()
    syms = [a.upper() for a in sys.argv[1:]] or comp["symbol"].tolist()
    ann_all = read_sql("select * from announcements")
    nse = NSEClient()
    total = 0
    for i, sym in enumerate(syms, 1):
        folder = DOC_DIR / sym
        folder.mkdir(parents=True, exist_ok=True)
        mpath = folder / "manifest.json"
        manifest = json.loads(mpath.read_text()) if mpath.exists() else {}
        docs = pick_documents(ann_all[ann_all["symbol"] == sym])
        docs += [(name, url, "Annual report") for name, url in annual_report_links(nse, sym)]
        ok = 0
        for name, url, subject in docs:
            status = save(nse, url, folder / name)
            if status not in ("failed", "not a PDF", "zip without PDF"):
                manifest[name] = url
                ok += 1
            else:
                print(f"    ✗ {name}: {status}  ({subject[:60]})")
        mpath.write_text(json.dumps(manifest, indent=1))
        types = sorted({n.split("_Q")[0].split("_FY")[0] for n in manifest})
        print(f"[{i}/{len(syms)}] {sym}: {ok}/{len(docs)} documents ({', '.join(types) or 'none'})")
        total += ok
    print(f"\n{total} documents in {DOC_DIR}. Next: python scripts/06_build_index.py")


if __name__ == "__main__":
    main()
