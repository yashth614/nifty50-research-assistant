"""Step 2b — official Ind AS results from NSE XBRL filings, for every company.

  python scripts/02b_load_xbrl.py --fetch            # try NSE's results API for all companies, then load
  python scripts/02b_load_xbrl.py --fetch INFY TCS   # only these
  python scripts/02b_load_xbrl.py                    # just load what is in data/xbrl/
  python scripts/02b_load_xbrl.py --list-tags FILE   # show the tags in one file (to check the mapping)

If NSE blocks the automatic download, save XBRL files by hand (nseindia.com → Corporate Filings →
"Integrated Filing - Financials", or "Financial Results" for quarters before Mar-2025 → click the XBRL link of
each CONSOLIDATED result) into data/xbrl/<SYMBOL>/ — or straight into data/xbrl/: each file names its own NSE
symbol, so loose files are sorted automatically and files of companies outside the list are skipped.

Rows go into financials(symbol, section, item, period_end, value, source='NSE XBRL'), ₹ crore. NSE XBRL is the
highest-priority source, so it wins over Yahoo/Screener for the same period.
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import XBRL_DIR  # noqa: E402
from src import universe  # noqa: E402
from src.db import replace_rows  # noqa: E402
from src.nse import NSEClient  # noqa: E402
from src.xbrl import company_ids, extract_items, parse_file, to_financials  # noqa: E402

SOURCE = "NSE XBRL"
EXTS = (".xml", ".html", ".htm", ".xbrl")


def _urls_in(obj) -> list[str]:
    if isinstance(obj, dict):
        return [u for v in obj.values() for u in _urls_in(v)]
    if isinstance(obj, list):
        return [u for v in obj for u in _urls_in(v)]
    if isinstance(obj, str) and obj.startswith("http") and "xbrl" in obj.lower() and obj.lower().endswith((".xml", ".html", ".htm")):
        return [obj]
    return []


def fetch(symbols: list[str]) -> None:
    nse = NSEClient()
    for i, sym in enumerate(symbols, 1):
        folder = XBRL_DIR / sym
        folder.mkdir(parents=True, exist_ok=True)
        links = []
        for period in ("Quarterly", "Half-Yearly", "Annual"):
            data = nse.json("/api/corporates-financial-results",
                            {"index": "equities", "period": period, "symbol": sym}) or []
            for rec in data if isinstance(data, list) else []:
                vals = [str(v).strip().lower() for v in rec.values()] if isinstance(rec, dict) else []
                if any(v in ("non-consolidated", "standalone") for v in vals):
                    continue
                links += _urls_in(rec)
        links = list(dict.fromkeys(links))
        got = 0
        for url in links:
            dest = folder / Path(url).name
            if dest.exists():
                continue
            data = nse.download(url)
            if data:
                dest.write_bytes(data)
                got += 1
        print(f"[{i}/{len(symbols)}] {sym}: {len(links)} XBRL links, {got} new files")
    print("If most companies show 0 links, NSE is blocking scripts — download XBRL files in your browser (see top of file).")


def files_by_symbol(known: set[str]) -> dict[str, list[Path]]:
    out: dict[str, list[Path]] = {}
    for p in XBRL_DIR.rglob("*"):
        if p.suffix.lower() not in EXTS:
            continue
        sym = p.parent.name.upper() if p.parent != XBRL_DIR else None
        if sym is None:                                     # loose file: use the symbol written inside it
            sym = company_ids(parse_file(p)[0]).get("symbol")
        if sym in known:
            out.setdefault(sym, []).append(p)
        elif sym is None:
            print(f"  skip {p.name}: the file doesn't name its company — move it into data/xbrl/<SYMBOL>/")
        else:
            print(f"  skip {p.name}: {sym} is not in the company list")
    return out


def load(symbols: list[str]) -> None:
    groups = files_by_symbol(set(symbols))
    frames = []
    for sym in symbols:
        files = groups.get(sym, [])
        if not files:
            continue
        parsed = []
        for p in files:
            items, basis = extract_items(p, (sym, None))
            if basis.startswith("other:"):
                print(f"  {sym}: skip {p.name} (belongs to {basis[6:]})")
                continue
            parsed.append((p, items, basis, items["period_end"].max() if len(items) else ""))
        if any(b == "consolidated" for _, _, b, _ in parsed):
            parsed = [x for x in parsed if x[2] != "standalone"]
        parsed.sort(key=lambda x: (x[3] or "", x[0].stat().st_mtime))   # newer filings win (restatements)
        parts = [to_financials(items).assign(order=k) for k, (_, items, _, _) in enumerate(parsed) if len(items)]
        if not parts:
            print(f"  {sym}: no usable facts — try --list-tags on one of its files")
            continue
        x = pd.concat(parts).sort_values("order").drop_duplicates(["section", "item", "period_end"], keep="last")
        x = x.drop(columns="order").assign(symbol=sym, source=SOURCE)
        q = x[(x["section"] == "quarterly") & (x["item"] == "Sales")]["period_end"]
        print(f"  {sym}: {len(parsed)} files, {len(x)} figures, quarters {q.min() if len(q) else '-'} → {q.max() if len(q) else '-'}")
        frames.append(x)
    if not frames:
        sys.exit("No XBRL data loaded. Run with --fetch, or save files into data/xbrl/ (see the top of this file).")
    new = pd.concat(frames, ignore_index=True)[["symbol", "section", "item", "period_end", "value", "source"]]
    allf = replace_rows("financials", new, ["symbol", "source"])
    print(f"\nfinancials: {allf['symbol'].nunique()} companies; XBRL for {new['symbol'].nunique()}; "
          f"sources: {allf['source'].value_counts().to_dict()}")


def list_tags(path: Path) -> None:
    facts, contexts, units = parse_file(path)
    print(f"{path.name}: {len(facts)} facts, {len(contexts)} contexts, ids={company_ids(facts)}, units={units}")
    seen = {}
    for f in facts:
        if f.value is not None and f.concept not in seen:
            c = contexts.get(f.context, {})
            seen[f.concept] = (f.value, c.get("start"), c.get("end") or c.get("instant"), c.get("dims"))
    for name, (v, s, e, dims) in sorted(seen.items()):
        print(f"  {name:70s} {v:>20,.2f}  {s or '':10s} → {e or '':10s} {'(segment)' if dims else ''}")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if "--list-tags" in sys.argv:
        list_tags(Path(args[0]))
        sys.exit()
    comp = universe.companies()
    if comp.empty:
        sys.exit("Run scripts/00_universe.py first.")
    syms = [a.upper() for a in args] or comp["symbol"].tolist()
    if "--fetch" in sys.argv:
        fetch(syms)
    load(syms)
