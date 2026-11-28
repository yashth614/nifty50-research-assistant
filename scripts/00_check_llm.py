"""Step 0 — check that the LLM settings in .env work, including tool calling.

Run:  python scripts/00_check_llm.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from config import LLM_API_KEY, LLM_BASE_URL, LLM_MODEL  # noqa: E402


def check() -> bool:
    from openai import OpenAI

    print(f"Base URL : {LLM_BASE_URL}\nModel    : {LLM_MODEL}")
    if not LLM_API_KEY or LLM_API_KEY.startswith("paste_"):
        print("API key  : MISSING — copy .env.example to .env and paste your key.")
        return False
    print(f"API key  : set (ends …{LLM_API_KEY[-4:]})")
    client = OpenAI(base_url=LLM_BASE_URL, api_key=LLM_API_KEY)

    try:
        ids = sorted(m.id for m in client.models.list())
        print(f"Models   : {len(ids)} available" + ("" if LLM_MODEL in ids else
              f" — '{LLM_MODEL}' NOT in the list. Some options: {[i for i in ids if 'gpt' in i or 'oss' in i][:15]}"))
    except Exception as ex:
        print(f"Models   : could not list ({ex})")

    tool = [{"type": "function", "function": {"name": "get_price", "description": "Latest share price",
             "parameters": {"type": "object", "properties": {"symbol": {"type": "string"}}, "required": ["symbol"]}}}]
    try:
        r = client.chat.completions.create(model=LLM_MODEL, tools=tool, messages=[
            {"role": "user", "content": "What is the latest share price of Infosys? Use the tool."}])
        calls = r.choices[0].message.tool_calls
        if calls:
            print(f"Tool call: OK → {calls[0].function.name}({calls[0].function.arguments})")
            return True
        print(f"Tool call: model answered without calling the tool: {r.choices[0].message.content!r}")
        return False
    except Exception as ex:
        print(f"Tool call: FAILED — {ex}")
        if "insufficient_quota" in str(ex) or "429" in str(ex):
            print("  → Add credit under Billing on platform.openai.com, or switch to Groq's free tier in .env.")
        elif "401" in str(ex):
            print("  → The key is wrong or revoked. Create a new one and update .env.")
        return False


if __name__ == "__main__":
    sys.exit(0 if check() else 1)
