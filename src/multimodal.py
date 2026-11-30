"""Multimodal extraction from PDF pages: tables, OCR of scanned pages, and descriptions of charts and slides.

Plain text extraction (page.get_text) loses three things in financial PDFs:
  1. Tables      — numbers survive but not which row and column they belong to.
                   → PyMuPDF's find_tables() recovers the grid; each table is stored as a Markdown table chunk.
  2. Scans       — a page that is a picture of text has no text layer at all.
                   → OCR: Tesseract through PyMuPDF if it is installed, otherwise the vision model transcribes it.
  3. Charts/slides — bar charts, trend lines and slide layouts are images or vector drawings, so they vanish.
                   → the page is rendered to a PNG and an image-capable LLM describes it in text (numbers, labels,
                     trends). That description is indexed like any other chunk.

Vision calls cost money, so they are off unless 06_build_index.py --vision is used, limited to the document types in
VISION_DOC_TYPES (default: investor presentations) and VISION_MAX_PAGES pages per document, and cached in
data/index/vision_cache.jsonl so rebuilding the index never pays for the same page twice.
"""
import base64
import hashlib
import json
import re
from pathlib import Path

from config import (INDEX_DIR, OCR_LANG, VISION_API_KEY, VISION_BASE_URL, VISION_DOC_TYPES, VISION_MAX_PAGES,
                    VISION_MODEL)

NUM_RE = re.compile(r"\(?-?[\d,]+\.?\d*\)?%?")
CACHE_PATH = INDEX_DIR / "vision_cache.jsonl"

VISION_PROMPT = (
    "You are reading one page of an Indian listed company's {doc_type} for a financial analyst. "
    "Describe only what is visible: every chart (type, title, axes, units, each labelled value and the trend), every "
    "table (as a Markdown table), and any diagram or slide layout that carries meaning (e.g. which numbers are "
    "highlighted, before/after comparisons). Copy numbers exactly with their units and periods (e.g. '₹ crore', "
    "'Q2 FY27', '%'). Do not guess values that are not printed. If the page has no chart, table or diagram, reply "
    "exactly NONE."
)
OCR_PROMPT = ("This page is a scanned image. Transcribe all of its text exactly, keeping table rows on separate lines "
              "with ' | ' between cells. Reply NONE if there is no text.")


# ---------------- tables ----------------
def looks_numeric(text: str, min_numbers: int = 40) -> bool:
    """Pages with many numbers are the ones that can hold tables; skipping the rest keeps indexing fast."""
    return sum(1 for t in text.split() if NUM_RE.fullmatch(t) and any(ch.isdigit() for ch in t)) >= min_numbers


def page_tables(page, max_words: int = 900) -> list[str]:
    """Tables on the page as Markdown strings (rows and columns kept)."""
    out = []
    try:
        found = page.find_tables()
    except Exception:
        return out
    for tab in getattr(found, "tables", []):
        if tab.row_count < 2 or tab.col_count < 2:
            continue
        try:
            md = tab.to_markdown(clean=True).strip()
        except Exception:
            continue
        cells = [c for row in tab.extract() for c in row if c not in (None, "")]
        if len(cells) < 4 or not md:
            continue
        words = md.split()
        out.append(md if len(words) <= max_words else " ".join(words[:max_words]) + " …")
    return out


# ---------------- page images ----------------
def has_visuals(page, min_drawings: int = 3) -> bool:
    """Embedded images, or enough vector drawing operations to be a chart (bars, lines, axes)."""
    try:
        if page.get_images(full=False):
            return True
        return len(page.get_drawings()) >= min_drawings
    except Exception:
        return False


def render_png(page, dpi: int = 110) -> bytes:
    return page.get_pixmap(dpi=dpi).tobytes("png")


# ---------------- OCR ----------------
class _QuietStderr:
    """Tesseract prints notes such as 'Image too small to scale!!' straight to the terminal from C code (file
    descriptor 2), which Python's warning filters cannot catch; point fd 2 at /dev/null while OCR runs."""

    def __enter__(self):
        import os
        import sys

        sys.stderr.flush()
        self._saved = os.dup(2)
        self._null = os.open(os.devnull, os.O_WRONLY)
        os.dup2(self._null, 2)

    def __exit__(self, *exc):
        import os

        os.dup2(self._saved, 2)
        os.close(self._saved)
        os.close(self._null)


def ocr_tesseract(page, dpi: int = 150) -> str | None:
    """Tesseract OCR through PyMuPDF. Returns None if Tesseract is not installed."""
    try:
        with _QuietStderr():
            tp = page.get_textpage_ocr(language=OCR_LANG, dpi=dpi, full=True)
        return page.get_text("text", textpage=tp)
    except Exception:
        return None


# ---------------- vision model ----------------
class Vision:
    """Calls an image-capable, OpenAI-compatible model, with a disk cache keyed on the page image and the model."""

    def __init__(self, enabled: bool):
        self.enabled = enabled and bool(VISION_API_KEY) and not VISION_API_KEY.startswith("paste_")
        self.cache = self._load_cache()
        self.calls = self.cached = self.errors = 0
        self._client = None

    @staticmethod
    def _load_cache() -> dict:
        cache = {}
        if CACHE_PATH.exists():
            for line in CACHE_PATH.open(encoding="utf-8"):
                try:
                    r = json.loads(line)
                    cache[r["key"]] = r["text"]
                except Exception:
                    continue
        return cache

    def _ask(self, png: bytes, prompt: str) -> str | None:
        key = hashlib.sha1(png + prompt.encode() + VISION_MODEL.encode()).hexdigest()
        if key in self.cache:
            self.cached += 1
            return self.cache[key]
        if not self.enabled:
            return None
        if self._client is None:
            from openai import OpenAI

            self._client = OpenAI(base_url=VISION_BASE_URL, api_key=VISION_API_KEY)
        url = "data:image/png;base64," + base64.b64encode(png).decode()
        try:
            r = self._client.chat.completions.create(model=VISION_MODEL, messages=[{"role": "user", "content": [
                {"type": "text", "text": prompt}, {"type": "image_url", "image_url": {"url": url}}]}])
            text = (r.choices[0].message.content or "").strip()
        except Exception as ex:
            self.errors += 1
            if self.errors <= 3:
                print(f"    vision call failed ({type(ex).__name__}: {str(ex)[:160]})")
            if self.errors == 3:
                print("    (further vision errors hidden; check VISION_MODEL supports images)")
            return None
        self.calls += 1
        self.cache[key] = text
        with CACHE_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"key": key, "model": VISION_MODEL, "text": text}, ensure_ascii=False) + "\n")
        return text

    def describe(self, page, doc_type: str) -> str | None:
        text = self._ask(render_png(page), VISION_PROMPT.format(doc_type=doc_type.replace("_", " ")))
        return None if not text or text.strip().upper().startswith("NONE") else text

    def transcribe(self, page) -> str | None:
        text = self._ask(render_png(page, dpi=150), OCR_PROMPT)
        return None if not text or text.strip().upper().startswith("NONE") else text

    def summary(self) -> str:
        return f"vision: {self.calls} new calls, {self.cached} from cache, {self.errors} errors"


def wants_vision(doc_type: str) -> bool:
    return doc_type in VISION_DOC_TYPES or "all" in VISION_DOC_TYPES


__all__ = ["Vision", "has_visuals", "looks_numeric", "ocr_tesseract", "page_tables", "wants_vision",
           "VISION_MAX_PAGES", "Path"]
