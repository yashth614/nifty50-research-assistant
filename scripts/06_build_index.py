"""Step 6 — chunk and index every company's documents in data/docs/<SYMBOL>/ (one index for all).

Run:  python scripts/06_build_index.py                  text + tables + OCR of scanned pages, with embeddings
      python scripts/06_build_index.py --vision         also describe charts/slides with an image-capable LLM
                                                        (costs API calls; VISION_DOC_TYPES, default presentations)
      python scripts/06_build_index.py --vision INFY TCS   rebuild only these companies, keep the rest of the index
Flags: --no-embed (BM25 only), --no-tables, --no-ocr, --force (allow a full rebuild that drops companies without PDFs).
Uses one process per CPU core (INDEX_WORKERS in .env to change; --vision runs one at a time).

OCR uses Tesseract if installed (macOS: brew install tesseract); otherwise, with --vision, the vision model
transcribes scanned pages; otherwise scanned pages are skipped as before.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.retrieval import build_index  # noqa: E402

if __name__ == "__main__":
    args = sys.argv[1:]
    syms = [a.upper() for a in args if not a.startswith("--")]
    t0 = time.time()
    n = build_index(embed="--no-embed" not in args, tables="--no-tables" not in args, ocr="--no-ocr" not in args,
                    vision="--vision" in args, symbols=syms or None, force="--force" in args)
    print(f"Indexed {n:,} chunks in {(time.time() - t0) / 60:.1f} min.")
