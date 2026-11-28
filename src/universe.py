"""The list of companies (Nifty 50) and helpers to turn a name like 'Infosys' or 'L&T' into an NSE symbol."""
import difflib
import re
from functools import lru_cache

import pandas as pd

from config import DB_PATH, DEFAULT_SYMBOL, EXTRA_ALIASES
from src.db import read_sql, table_exists

SUFFIXES = r"\b(ltd|limited|corporation|corp|company|co|india|of|the|and|services|industries|enterprises)\b\.?"


def short_name(name: str) -> str:
    """'Tata Consultancy Services Ltd.' → 'Tata Consultancy Services' (drops Ltd./Limited only)."""
    return re.sub(r"\s+(ltd\.?|limited)\s*$", "", name.strip(), flags=re.I).strip()


def make_aliases(symbol: str, name: str) -> list[str]:
    al = [short_name(name)] + EXTRA_ALIASES.get(symbol, [])
    if symbol.isalpha() and len(symbol) >= 3:
        al.append(symbol)
    return list(dict.fromkeys(a for a in al if a))


def _mtime() -> float:
    return DB_PATH.stat().st_mtime if DB_PATH.exists() else 0.0


@lru_cache(maxsize=4)
def _companies(_stamp: float) -> pd.DataFrame:
    if not table_exists("companies"):
        return pd.DataFrame(columns=["symbol", "name", "industry", "isin", "yahoo", "aliases", "adr"])
    return read_sql("select * from companies order by name")


def companies() -> pd.DataFrame:
    return _companies(_mtime())


def symbols() -> list[str]:
    return companies()["symbol"].tolist()


def get(symbol: str) -> dict:
    df = companies()
    row = df[df["symbol"] == symbol.upper()]
    if row.empty:
        return {"symbol": symbol.upper(), "name": symbol.upper(), "short": symbol.upper(), "industry": "",
                "yahoo": f"{symbol.upper()}.NS", "aliases": [symbol.upper()], "adr": ""}
    r = row.iloc[0].to_dict()
    r["aliases"] = [a for a in str(r.get("aliases", "")).split("|") if a]
    r["short"] = short_name(r["name"])
    return r


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9&]", "", re.sub(SUFFIXES, "", s.lower()))


def resolve(text: str | None) -> str | None:
    """Best-matching symbol for a name, alias or symbol; None if nothing is close."""
    if not text:
        return None
    df = companies()
    if df.empty:
        return text.upper()
    t = text.strip()
    if t.upper() in set(df["symbol"]):
        return t.upper()
    nt = _norm(t)
    keys = {}
    for r in df.itertuples():
        for a in [r.name, *str(r.aliases).split("|")]:
            if a:
                keys.setdefault(_norm(a), r.symbol)
    if nt in keys:
        return keys[nt]
    for k, sym in keys.items():          # 'infosys share price' contains 'infosys'
        if k and len(k) >= 3 and (k in nt or nt in k):
            return sym
    close = difflib.get_close_matches(nt, list(keys), n=1, cutoff=0.8)
    return keys[close[0]] if close else None


def default_symbol() -> str:
    syms = symbols()
    return DEFAULT_SYMBOL if DEFAULT_SYMBOL in syms or not syms else syms[0]
