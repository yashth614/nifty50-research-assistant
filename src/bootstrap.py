"""Deployment helpers (Streamlit Community Cloud).

1. secrets_to_env(): Streamlit Cloud keeps settings in "Secrets" (TOML). Copy the top-level ones into environment
   variables before config.py is imported, so the same code works locally (.env) and deployed (Secrets).
2. ensure_data(): the app needs ~400 MB of data that is not in the GitHub repo (research.db, the search index).
   On first start it downloads them from the Hugging Face dataset named in DATA_REPO (made by
   scripts/08_prepare_deploy.py). Locally, where the files already exist, it does nothing.
"""
import os
from pathlib import Path

NEEDED = ["research.db", "index/chunks.db", "index/embeddings.npy"]


def secrets_to_env() -> None:
    try:
        import streamlit as st

        if st.secrets.load_if_toml_exists():
            for k, v in st.secrets.items():
                if isinstance(v, (str, int, float, bool)) and k not in os.environ:
                    os.environ[k] = str(v)
    except Exception:
        pass


def missing(data_dir: Path) -> list[str]:
    have_index = (data_dir / "index" / "chunks.db").exists() or (data_dir / "index" / "chunks.jsonl").exists()
    out = [f for f in NEEDED if not (data_dir / f).exists()]
    return [f for f in out if not (f == "index/chunks.db" and have_index)]


def ensure_data(data_dir: Path) -> str | None:
    """Download the data from DATA_REPO if any needed file is missing. Returns the repo id if it downloaded."""
    repo = os.getenv("DATA_REPO", "").strip()
    if not repo or not missing(data_dir):
        return None
    from huggingface_hub import hf_hub_download

    token = os.getenv("HF_TOKEN") or None
    for name in ("research.db", "index/chunks.db", "index/embeddings.npy", "companies.csv"):
        if (data_dir / name).exists():
            continue
        try:                       # one file at a time, so a wrong name or a missing permission gives a clear error
            hf_hub_download(repo_id=repo, filename=name, repo_type="dataset", local_dir=str(data_dir), token=token)
        except Exception as ex:
            if name == "companies.csv":
                continue           # optional
            raise RuntimeError(f"{name}: {type(ex).__name__}: {str(ex)[:250]}") from ex
    still = missing(data_dir)
    if still:
        raise RuntimeError(f"downloaded, but these files are still missing in {data_dir}: {still}")
    return repo
