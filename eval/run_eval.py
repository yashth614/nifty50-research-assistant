"""Evaluation — the same model with and without the research tools, on the same questions.

Run:  python eval/run_eval.py
Reads eval/questions.jsonl (your own; fill in "gold") and eval/indfin.jsonl (if present).
Writes eval/results.csv. Numeric gold answers are scored automatically (every gold number must appear in the
answer within ±1%, allowing %/fraction and crore/million conversions); text answers are left for manual marking.
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.llm import Agent  # noqa: E402
from src.verify import _ignorable, extract_numbers, matches  # noqa: E402

SCALES = (1, 100, 0.01, 10, 0.1)   # %, fraction, and ₹ crore ↔ ₹ million (1 crore = 10 million)


def load_questions() -> list[dict]:
    qs = []
    for name in ("questions.jsonl", "indfin.jsonl"):
        p = ROOT / "eval" / name
        if p.exists():
            qs += [json.loads(line) for line in p.open(encoding="utf-8") if line.strip()]
    return qs


def score(answer: str, gold: str):
    gold_nums = [v for v in extract_numbers(gold or "") if not _ignorable(v)]
    if not gold_nums:
        return None  # text answer → mark by hand
    ans = extract_numbers(answer)
    return all(matches(g, ans, SCALES) for g in gold_nums)


def main():
    agent = Agent()
    rows = []
    for q in load_questions():
        print(f"[{q['id']}] {q['question'][:80]}")
        plain = agent.ask_plain(q["question"])
        rag = agent.ask(q["question"])
        rows.append({**q, "plain_answer": plain, "rag_answer": rag["answer"],
                     "plain_correct": score(plain, q.get("gold")), "rag_correct": score(rag["answer"], q.get("gold")),
                     "rag_sources": "; ".join(f"[{s}] {l}" for s, l in rag["sources"]),
                     "rag_unverified_numbers": rag["unverified_numbers"], "manual_mark": ""})
    df = pd.DataFrame(rows)
    out = ROOT / "eval" / "results.csv"
    df.to_csv(out, index=False)
    auto = df[df["rag_correct"].notna()]
    if len(auto):
        print(f"\nAuto-scored numeric questions: {len(auto)}")
        print(f"  LLM alone : {auto['plain_correct'].astype(bool).mean():.0%}")
        print(f"  With tools: {auto['rag_correct'].astype(bool).mean():.0%}")
        if "tier" in auto:
            print(auto.groupby("tier")[["plain_correct", "rag_correct"]].mean().round(2))
    print(f"Saved {out} — fill 'manual_mark' for text questions.")


if __name__ == "__main__":
    main()
