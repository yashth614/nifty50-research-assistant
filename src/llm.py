"""Function-calling loop: the LLM picks tools, we run them, it answers with [S#] citations."""
import json
import re
from datetime import date

from config import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL, UNIVERSE_NAME
from src import universe
from src.tools import DISPATCH, TOOLS
from src.verify import unverified_numbers

MAX_TOOL_CHARS = 12000   # cap per tool result so long passages don't overflow the context


def system_prompt(company: str | None = None) -> str:
    focus = ""
    if company:
        c = universe.get(company)
        focus = (f"\nThe user currently has {c['short']} ({c['symbol']}, {c.get('industry', '')}) selected. If they say "
                 f"'this company', 'it' or name no company, they mean {c['symbol']}.")
    return f"""You are an equity research assistant covering the {UNIVERSE_NAME} companies listed on NSE. Today is {date.today():%d %b %Y}.{focus}

Rules:
1. Get facts from the tools. Do not use memory for numbers, dates or events. Pass the company's NSE symbol (or name) to every company tool; use list_companies if unsure which company is meant.
2. Never do arithmetic yourself. Ratios, growth, profit changes and comparisons come from get_ratios, get_financials, explain_profit_change and compare_companies.
3. End every sentence that states a fact or number with its source id in square brackets, e.g. [S3] or [S2, S5]. Use only ids given in tool results.
4. Financial figures are in ₹ crore unless the tool says otherwise.
5. If the tools don't contain the answer, say so plainly instead of guessing.
6. "Why did profit change?" → explain_profit_change first, then search_documents for that company (concall, press_release, results, presentation) for management's explanation. Name the biggest drivers first.
6b. Document passages labelled "table" keep rows and columns: read each number with its row and column header. Passages labelled "visual" are descriptions of charts or slides made when the index was built: cite them like text, and treat their numbers as figures read off a chart.
7. "What are the risks?" → search_documents for that company: risks, headwinds, uncertainty, litigation, contingent liabilities, regulation, competition, currency; group and cite them.
8. Comparisons, rankings and screens across companies ("which bank has the highest ROE", "compare TCS and Infosys") → compare_companies, then explain.
9. Banks and other financial companies: revenue/margin ratios built for industrial companies can mislead — say so and focus on profit, ROE, P/B and what the filings say.
10. Be concise and structured. This is research, not investment advice: never tell the user to buy or sell.
Fiscal year runs April–March: FY27 = Apr 2026–Mar 2027; Q1 = Apr–Jun, Q2 = Jul–Sep, Q3 = Oct–Dec, Q4 = Jan–Mar."""


class SourceRegistry:
    """Gives each distinct source label a stable id (S1, S2, …), shared across calls when making a report."""

    def __init__(self):
        self.items: list[tuple[str, str]] = []

    def add(self, label: str) -> str:
        for sid, lab in self.items:
            if lab == label:
                return sid
        sid = f"S{len(self.items) + 1}"
        self.items.append((sid, label))
        return sid

    def label(self, sid: str) -> str | None:
        return next((lab for s, lab in self.items if s == sid), None)


def cited_ids(text: str) -> list[str]:
    ids = []
    for group in re.findall(r"\[([^\]]+)\]", text):
        for sid in re.findall(r"S\d+", group):
            if sid not in ids:
                ids.append(sid)
    return ids


class Agent:
    def __init__(self, base_url: str | None = None, api_key: str | None = None, model: str | None = None):
        from openai import OpenAI

        self.client = OpenAI(base_url=base_url or LLM_BASE_URL, api_key=api_key or LLM_API_KEY or "not-needed")
        self.model = model or LLM_MODEL
        self.temperature = 0.1   # dropped automatically for models that don't accept it (e.g. OpenAI reasoning models)

    def _call(self, **kw):
        if self.temperature is not None:
            kw["temperature"] = self.temperature
        try:
            return self.client.chat.completions.create(model=self.model, **kw)
        except Exception as ex:
            if self.temperature is not None and "temperature" in str(ex).lower():
                self.temperature = None
                kw.pop("temperature", None)
                return self.client.chat.completions.create(model=self.model, **kw)
            raise

    def _create(self, messages, tool_choice="auto"):
        return self._call(messages=messages, tools=TOOLS, tool_choice=tool_choice)

    def ask(self, question: str, history: list[dict] | None = None, registry: SourceRegistry | None = None,
            max_rounds: int = 5, company: str | None = None) -> dict:
        registry = registry or SourceRegistry()
        messages = [{"role": "system", "content": system_prompt(company)}, *(history or []),
                    {"role": "user", "content": question}]
        evidence, tool_log, answer = [], [], ""
        for _ in range(max_rounds):
            msg = self._create(messages).choices[0].message
            if not msg.tool_calls:
                answer = msg.content or ""
                break
            messages.append({"role": "assistant", "content": msg.content or "",
                             "tool_calls": [{"id": tc.id, "type": "function",
                                             "function": {"name": tc.function.name,
                                                          "arguments": tc.function.arguments}}
                                            for tc in msg.tool_calls]})
            for tc in msg.tool_calls:
                name = tc.function.name
                try:
                    args = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {}
                try:
                    results = DISPATCH[name](**args)
                except KeyError:
                    results = [{"source": "tool error", "content": f"Unknown tool {name}"}]
                except Exception as ex:  # bad arguments, missing data …
                    results = [{"source": f"tool error ({name})", "content": str(ex)}]
                payload = [{"id": registry.add(r["source"]), "source": r["source"], "content": r["content"]}
                           for r in results]
                text = json.dumps(payload, ensure_ascii=False, default=str)
                evidence.append(text)
                tool_log.append({"tool": name, "args": args, "sources": [p["id"] for p in payload]})
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": text[:MAX_TOOL_CHARS]})
        else:  # ran out of rounds → force a final answer from what we have
            answer = self._create(messages, tool_choice="none").choices[0].message.content or ""

        ids = cited_ids(answer)
        return {
            "answer": answer,
            "sources": [(sid, registry.label(sid)) for sid in ids if registry.label(sid)],
            "unknown_citations": [sid for sid in ids if registry.label(sid) is None],
            "unverified_numbers": unverified_numbers(answer, "\n".join(evidence)),
            "tool_log": tool_log,
        }

    def ask_plain(self, question: str) -> str:
        """Baseline for evaluation: the same model with no tools and no documents."""
        r = self._call(messages=[
            {"role": "system", "content": f"You are a financial analyst covering Indian {UNIVERSE_NAME} companies. Answer concisely."},
            {"role": "user", "content": question}])
        return r.choices[0].message.content or ""
