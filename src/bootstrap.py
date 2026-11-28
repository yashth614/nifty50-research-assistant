"""Deployment helpers (Streamlit Community Cloud).

1. secrets_to_env(): Streamlit Cloud keeps settings in "Secrets" (TOML). Copy the top-level ones into environment
   variables before config.py is imported, so the same code works locally (.env) and deployed (Secrets).
2. ensure_data(): the app needs ~400 MB of data that is not in the GitHub repo (research.db, the search index).
   On first start it downloads them from the Hugging Face dataset named in DATA_REPO (made by
   scripts/08_prepare_deploy.py). Locally, where the files already exist, it does nothing.
"""
import os
import threading
import time
from pathlib import Path

_lock = threading.Lock()                # two visitors at once → only one download
_last_check = {"t": 0.0, "remote": None}
CHECK_EVERY_S = 1800                    # look for a newer dataset version at most every 30 minutes
REV_FILE = ".data_revision"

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


def _remote_revision(repo: str) -> str | None:
    """Commit id of the dataset on Hugging Face (checked at most every 30 minutes)."""
    if time.time() - _last_check["t"] < CHECK_EVERY_S:
        return _last_check["remote"]
    try:
        from huggingface_hub import HfApi

        _last_check["remote"] = HfApi().dataset_info(repo, token=os.getenv("HF_TOKEN") or None).sha
    except Exception:
        pass                              # offline or rate-limited → keep using what we have
    _last_check["t"] = time.time()
    return _last_check["remote"]


def needs_download(data_dir: Path) -> bool:
    """True if a data file is missing, or the dataset on Hugging Face has a newer version than the local copy."""
    repo = os.getenv("DATA_REPO", "").strip()
    if not repo:
        return False
    if missing(data_dir):
        return True
    local = (data_dir / REV_FILE).read_text().strip() if (data_dir / REV_FILE).exists() else None
    remote = _remote_revision(repo)
    return bool(remote and remote != local)


def ensure_data(data_dir: Path) -> str | None:
    """Download the data from DATA_REPO if it is missing or outdated. Returns the repo id if it downloaded."""
    repo = os.getenv("DATA_REPO", "").strip()
    if not repo:
        return None
    with _lock:
        if not needs_download(data_dir):
            return None
        return _download(repo, data_dir, refresh=not missing(data_dir))


def _download(repo: str, data_dir: Path, refresh: bool = False) -> str:
    from huggingface_hub import HfApi, hf_hub_download

    token = os.getenv("HF_TOKEN") or None
    rev = HfApi().dataset_info(repo, token=token).sha
    for name in ("research.db", "index/chunks.db", "index/embeddings.npy", "companies.csv"):
        if (data_dir / name).exists() and not refresh:
            continue
        try:                       # one file at a time, so a wrong name or a missing permission gives a clear error
            hf_hub_download(repo_id=repo, filename=name, repo_type="dataset", local_dir=str(data_dir), token=token,
                            revision=rev, force_download=refresh)
        except Exception as ex:
            if name == "companies.csv":
                continue           # optional
            raise RuntimeError(f"{name}: {type(ex).__name__}: {str(ex)[:250]}") from ex
    still = missing(data_dir)
    if still:
        raise RuntimeError(f"downloaded, but these files are still missing in {data_dir}: {still}")
    (data_dir / REV_FILE).write_text(rev or "")
    _last_check.update(t=time.time(), remote=rev)
    return repo
