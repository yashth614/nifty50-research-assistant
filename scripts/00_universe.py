"""Step 0 — the current Nifty 50 constituents → table `companies`.

Run:  python scripts/00_universe.py
Tries, in order: the official CSV on niftyindices.com → nselib → a CSV you save by hand as data/universe.csv
(columns: Company Name, Industry, Symbol, Series, ISIN Code — the same as the official file).
"""
import io
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import ADR_TICKERS, DATA_DIR, UNIVERSE_CSV_URL, UNIVERSE_NAME  # noqa: E402
from src.db import write_df  # noqa: E402
from src.universe import make_aliases  # noqa: E402

UA = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 Chrome/124.0 Safari/537.36"}


def from_niftyindices() -> pd.DataFrame:
    import requests

    r = requests.get(UNIVERSE_CSV_URL, headers=UA, timeout=30)
    r.raise_for_status()
    return pd.read_csv(io.StringIO(r.text))


def from_nselib() -> pd.DataFrame:
    from nselib import capital_market

    return capital_market.nifty50_equity_list()


def normalise(df: pd.DataFrame) -> pd.DataFrame:
    cols = {c.lower().strip(): c for c in df.columns}

    def pick(*keys):
        return next((cols[c] for c in cols if any(k in c for k in keys)), None)

    sym, name = pick("symbol"), pick("company", "name")
    if not sym:
        raise ValueError(f"No symbol column in {list(df.columns)}")
    out = pd.DataFrame({
        "symbol": df[sym].astype(str).str.strip().str.upper(),
        "name": df[name].astype(str).str.strip() if name else df[sym],
        "industry": df[pick("industry")].astype(str).str.strip() if pick("industry") else "",
        "isin": df[pick("isin")].astype(str).str.strip() if pick("isin") else "",
    })
    if pick("series"):
        out = out[df[pick("series")].astype(str).str.strip().str.upper().isin(["EQ", "BE", "NAN", ""])]
    out = out[out["symbol"].str.len() > 0].drop_duplicates("symbol")
    out["yahoo"] = out["symbol"] + ".NS"
    out["aliases"] = [("|".join(make_aliases(s, n))) for s, n in zip(out["symbol"], out["name"])]
    out["adr"] = out["symbol"].map(ADR_TICKERS).fillna("")
    return out.reset_index(drop=True)


def main():
    df = None
    for name, fn in (("niftyindices.com CSV", from_niftyindices), ("nselib", from_nselib)):
        try:
            df = normalise(fn())
            print(f"Got {len(df)} companies from {name}")
            break
        except Exception as ex:
            print(f"{name} failed: {ex}")
    manual = DATA_DIR / "universe.csv"
    if df is None and manual.exists():
        df = normalise(pd.read_csv(manual))
        print(f"Got {len(df)} companies from {manual}")
    if df is None or df.empty:
        sys.exit(f"Could not get the {UNIVERSE_NAME} list. Download it from {UNIVERSE_CSV_URL} in your browser, "
                 f"save it as {manual} and run this again.")
    write_df(df, "companies")
    df.to_csv(DATA_DIR / "companies.csv", index=False)
    print(df[["symbol", "name", "industry"]].to_string(index=False))
    print(f"\nIndustries: {df['industry'].value_counts().to_dict()}")
    adr = df[df["adr"] != ""]["symbol"].tolist()
    print(f"US-listed (SEC 20-F available): {adr}")


if __name__ == "__main__":
    main()
