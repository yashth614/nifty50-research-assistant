"""Step 7 (evaluation) — IndFin-Bench questions about the companies in our list (Hugging Face).

With all Nifty 50 companies loaded, the multi-company questions (comparisons) become usable too.
Run:  python scripts/07_get_indfin.py
Writes eval/indfin.jsonl. Licence CC BY-NC 4.0: use for evaluation only — never for tuning or training.
Read every question: some rows in the dataset have answers that don't match the question.
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import universe  # noqa: E402

OUT = ROOT / "eval" / "indfin.jsonl"


def main():
    from datasets import load_dataset

    ds = None
    for name in ("cofacto/IndFin-Bench", "Cofacto/IndFin-Bench", "CompoundingAI/IndFin-Bench"):
        try:
            ds = load_dataset(name)["train"].to_pandas()
            print(f"Loaded {name}: {len(ds)} questions")
            break
        except Exception as ex:
            print(f"  {name}: {ex}")
    if ds is None:
        sys.exit("Could not load IndFin-Bench.")
    aliases = {a: r.symbol for r in universe.companies().itertuples() for a in universe.get(r.symbol)["aliases"] if len(a) >= 3}
    pat = re.compile("|".join(rf"\b{re.escape(a)}\b" for a in sorted(aliases, key=len, reverse=True)), re.IGNORECASE)

    def companies_in(q):
        return sorted({aliases[m.group(0)] for m in pat.finditer(q) if m.group(0) in aliases} |
                      {aliases[k] for k in aliases if re.search(rf"\b{re.escape(k)}\b", q, re.I)})

    ds["companies"] = ds["Question"].map(companies_in)
    sel = ds[ds["companies"].map(len) > 0]
    print(f"Questions mentioning our companies: {len(sel)} of {len(ds)}")
    print(sel["Complexity_Category"].value_counts().to_string())
    OUT.parent.mkdir(exist_ok=True)
    with OUT.open("w", encoding="utf-8") as f:
        for r in sel.itertuples():
            f.write(json.dumps({"id": f"indfin-{r.Question_Num}", "question": r.Question, "gold": r.Atomic_Fact,
                                "tier": r.Complexity_Category, "companies": r.companies, "source": "IndFin-Bench"}, ensure_ascii=False) + "\n")
    print(f"Wrote {OUT}")


if __name__ == "__main__":
    main()
