"""Step 8 (deployment) — package the data the deployed app needs and upload it to a private Hugging Face dataset.

The GitHub repo holds only code. The app's data (~400 MB) goes to a Hugging Face dataset, and the deployed app
downloads it on first start (src/bootstrap.py). The 3.2 GB of PDFs are NOT needed: the app searches the index.

Run:  python scripts/08_prepare_deploy.py                          (build deploy_data/ only)
      python scripts/08_prepare_deploy.py --upload YOURNAME/nifty50-research-data
                                                                   (build, then upload; run `hf auth login` first)
"""
import shutil
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import DATA_DIR, DB_PATH, INDEX_DIR, ROOT  # noqa: E402
from src.retrieval import export_sqlite  # noqa: E402

OUT = ROOT / "deploy_data"


def main():
    if not DB_PATH.exists() or not (INDEX_DIR / "embeddings.npy").exists():
        sys.exit("Missing data/research.db or data/index/embeddings.npy — run the data scripts first.")
    (OUT / "index").mkdir(parents=True, exist_ok=True)

    print("1/4 copying research.db (consistent snapshot)…")
    if (OUT / "research.db").exists():
        (OUT / "research.db").unlink()
    src, dst = sqlite3.connect(DB_PATH), sqlite3.connect(OUT / "research.db")
    src.backup(dst)
    dst.execute("vacuum")
    src.close(), dst.close()

    print("2/4 converting the index text to SQLite (chunks.jsonl → chunks.db)…")
    if (INDEX_DIR / "chunks.jsonl").exists():
        n = export_sqlite(INDEX_DIR / "chunks.jsonl", OUT / "index" / "chunks.db")
    elif (INDEX_DIR / "chunks.db").exists():
        shutil.copy2(INDEX_DIR / "chunks.db", OUT / "index" / "chunks.db")
        n = sqlite3.connect(OUT / "index" / "chunks.db").execute("select count(*) from chunks").fetchone()[0]
    else:
        sys.exit("No index — run scripts/06_build_index.py first.")

    print("3/4 copying embeddings and company list…")
    shutil.copy2(INDEX_DIR / "embeddings.npy", OUT / "index" / "embeddings.npy")
    if (DATA_DIR / "companies.csv").exists():
        shutil.copy2(DATA_DIR / "companies.csv", OUT / "companies.csv")

    import numpy as np

    rows = np.load(OUT / "index" / "embeddings.npy", mmap_mode="r").shape[0]
    if rows != n:
        sys.exit(f"Index mismatch: {n} chunks but {rows} embedding rows — rebuild with scripts/06_build_index.py")
    size = sum(f.stat().st_size for f in OUT.rglob("*") if f.is_file()) / 1e6
    print(f"   deploy_data/ ready: {n:,} chunks, {size:,.0f} MB")

    if "--upload" in sys.argv:
        repo = sys.argv[sys.argv.index("--upload") + 1]
        from huggingface_hub import HfApi

        api = HfApi()
        print(f"4/4 uploading to the private dataset {repo} (a few minutes)…")
        api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
        api.upload_folder(repo_id=repo, repo_type="dataset", folder_path=str(OUT),
                          commit_message="Data for the NIFTY 50 research assistant")
        print(f"   done: https://huggingface.co/datasets/{repo}")
        print(f"   In Streamlit Cloud secrets set DATA_REPO = \"{repo}\" and HF_TOKEN = a read token.")
    else:
        print("4/4 skipped upload. To upload: hf auth login, then rerun with --upload YOURNAME/nifty50-research-data")


if __name__ == "__main__":
    main()
