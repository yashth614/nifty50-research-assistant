"""Step 6 — chunk and index every company's documents in data/docs/<SYMBOL>/ (one index for all).

Run:  python scripts/06_build_index.py            (BM25 + embeddings; downloads a ~130 MB model once)
      python scripts/06_build_index.py --no-embed (BM25 only, faster, no model download)
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.retrieval import build_index  # noqa: E402

if __name__ == "__main__":
    n = build_index(embed="--no-embed" not in sys.argv)
    print(f"Indexed {n} chunks.")
