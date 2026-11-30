"""Merge two search indexes: companies present in the CURRENT index (data/index) are kept from it; every other company
is taken from a BASE index (default: deploy_data/index, the copy last uploaded). Use it when a rebuild covered only
some companies and the others must come back without re-downloading their PDFs.

Run:  python scripts/06c_merge_index.py                       base = deploy_data/index
      python scripts/06c_merge_index.py path/to/other/index   base = that folder (chunks.db or chunks.jsonl + embeddings.npy)

The current data/index is first copied to data/index_backup_<date-time>/, so nothing is lost.
"""
import json
import shutil
import sqlite3
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import INDEX_DIR, ROOT  # noqa: E402

FIELDS = ("symbol", "file", "doc_type", "period", "loc", "section", "url", "page", "kind", "text", "index_text")


def load(folder: Path) -> tuple[list[dict], np.ndarray]:
    emb = np.load(folder / "embeddings.npy", mmap_mode="r")
    if (folder / "chunks.jsonl").exists():
        chunks = [json.loads(line) for line in (folder / "chunks.jsonl").open(encoding="utf-8")]
    elif (folder / "chunks.db").exists():
        con = sqlite3.connect(folder / "chunks.db")
        cols = [r[1] for r in con.execute("pragma table_info(chunks)")]
        chunks = [dict(zip(cols, row)) for row in con.execute("select * from chunks order by id")]
        con.close()
    else:
        sys.exit(f"No chunks.jsonl or chunks.db in {folder}")
    if len(chunks) != emb.shape[0]:
        sys.exit(f"{folder}: {len(chunks)} chunks but {emb.shape[0]} embedding rows — not a consistent index")
    return chunks, emb


def main():
    base_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "deploy_data" / "index"
    cur, cur_emb = load(INDEX_DIR)
    base, base_emb = load(base_dir)
    have = {c["symbol"] for c in cur}
    rows = [i for i, c in enumerate(base) if c.get("symbol") not in have]
    added = sorted({base[i]["symbol"] for i in rows})
    print(f"current index: {len(cur):,} chunks for {len(have)} companies ({', '.join(sorted(have))})")
    print(f"base index:    {len(base):,} chunks; taking {len(rows):,} chunks for {len(added)} other companies")

    backup = ROOT / "data" / f"index_backup_{datetime.now():%Y%m%d_%H%M}"
    shutil.copytree(INDEX_DIR, backup)
    print(f"backup of the current index: {backup}")

    merged = cur + [base[i] for i in rows]
    emb = np.vstack([np.asarray(cur_emb, dtype=np.float32), np.asarray(base_emb[rows], dtype=np.float32)])
    with (INDEX_DIR / "chunks.jsonl").open("w", encoding="utf-8") as f:
        for i, c in enumerate(merged):
            out = {k: c.get(k) for k in FIELDS}
            out["kind"] = out["kind"] or "text"
            out["id"] = i
            f.write(json.dumps(out, ensure_ascii=False) + "\n")
    np.save(INDEX_DIR / "embeddings.npy", emb)
    if (INDEX_DIR / "chunks.db").exists():
        (INDEX_DIR / "chunks.db").unlink()
    print(f"merged index: {len(merged):,} chunks for {len(have) + len(added)} companies. "
          f"Next: python scripts/08_prepare_deploy.py --upload YOURNAME/nifty50-research-data")


if __name__ == "__main__":
    main()
