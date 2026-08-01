import os
import json
import random
import datetime
import asyncio
import aiohttp
import sys
from dotenv import load_dotenv
from typing import Optional
from langchain_core.tools import tool

load_dotenv()
TIMEOUT = aiohttp.ClientTimeout(total=60)


def load_config() -> tuple[str, str, str]:
    api_key = os.environ.get("GEMINI_AI_API_KEY")
    if not api_key:
        print("[Error]: GEMINI_AI_API_KEY is not set in the environment", file=sys.stderr)
        raise SystemExit(2)

    base_url = os.environ.get("GEMINI_BASE_URL")
    if not base_url:
        print("[Error]: GEMINI_BASE_URL is not set in the environment", file=sys.stderr)
        raise SystemExit(2)

    url_version = os.environ.get("GEMINI_API_VERSION")
    if not url_version:
        print("[Error]: GEMINI_API_VERSION is not set in the environment", file=sys.stderr)
        raise SystemExit(2)

    model = os.environ.get("GEMINI_MODEL")
    if not model:
        print("[Error]: GEMINI_MODEL is not set in the environment", file=sys.stderr)
        raise SystemExit(2)

    api_base_url_versioned = base_url.rstrip("/") + "/" + url_version.strip("/")
    return api_key, api_base_url_versioned, model


@tool
def calculator(a: int, b: int) -> int:
    """Add two integers and return the result."""
    return a + b


@tool
def current_time() -> str:
    """Return the current date and time as a string."""
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


@tool
def random_joke() -> str:
    """Return a random joke."""
    jokes = [
        "Why don't scientists trust atoms? Because they make up everything.",
        "Why did the scarecrow win an award? Because he was outstanding in his field.",
        "I told my computer I needed a break. Now it won't stop sending me Kit-Kat ads.",
    ]
    return random.choice(jokes)


TOOLS = {
    "calculator": calculator,
    "current_time": current_time,
    "random_joke": random_joke,
}

print("=== Tool Schemas ===\n")
for t in TOOLS.values():
    print(f"Tool:        {t.name}")
    print(f"Description: {t.description}")
    print(f"Schema:      {json.dumps(t.args_schema.schema(), indent=2)}")
    print()


TOOL_DESCRIPTIONS = "\n".join(
    f"  {t.name}: {t.description} | args: {t.args_schema.schema().get('properties', {})}"
    for t in TOOLS.values()
)

SYSTEM_PROMPT = f"""
You are a tool-calling assistant. Respond with EXACTLY one JSON object, no extra text.

Available tools:
{TOOL_DESCRIPTIONS}

If the user query matches a tool, respond with:
  {{"tool": "<tool_name>", "args": {{...}}}}

If no tool fits, respond with:
  {{"tool": null, "response": "<your reply>"}}

Examples:
  User: "add 3 and 5"        → {{"tool": "calculator", "args": {{"a": 3, "b": 5}}}}
  User: "what time is it?"   → {{"tool": "current_time", "args": {{}}}}
  User: "tell me a joke"     → {{"tool": "random_joke", "args": {{}}}}
  User: "what is the sky?"   → {{"tool": null, "response": "The sky is the atmosphere above Earth."}}
""".strip()



async def call_llm(
    session: aiohttp.ClientSession,
    api_url: str,
    api_key: str,
    model: str,
    user_query: str,
) -> Optional[dict]:
    url = f"{api_url}/openai/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type":  "application/json",
    }
    payload = {
        "model":           model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": user_query},
        ],
        "temperature":     0,
        "response_format": {"type": "json_object"},
    }
    async with session.post(url, json=payload, headers=headers) as r:
        body = await r.json(content_type=None)
        if r.status != 200:
            detail = body.get("error", body) if isinstance(body, dict) else body
            raise RuntimeError(f"HTTP {r.status}: {detail}")

    raw = body.get("choices", [])[0].get("message", {}).get("content") or ""
    raw = raw.split("</thought>")[-1].strip()

    for line in reversed(raw.splitlines()):
        line = line.strip()
        if not line:
            continue
        try:
            result = json.loads(line)
            if isinstance(result, dict):
                return result
        except json.JSONDecodeError:
            continue

    return None


async def agent(session: aiohttp.ClientSession, api_url: str, api_key: str, model: str, query: str) -> str:
    print(f"  [LLM deciding tool for: {query!r}]")
    decision = await call_llm(session, api_url, api_key, model, query)

    if decision is None:
        return "Failed to parse LLM response."

    tool_name = decision.get("tool")

    if not tool_name:
        return decision.get("response", "No response.")

    if tool_name not in TOOLS:
        return f"Unknown tool: {tool_name}"

    args = decision.get("args", {})
    print(f"  [calling {tool_name}({args})]")
    return str(TOOLS[tool_name].invoke(args))


async def main() -> None:
    api_key, api_url, model = load_config()

    queries = [
        "would you please sum these 45, 31 and 34", ## fails to add 3 numbers, only adds 2 (like didn't know we can add(add(45,31), 34))
        "I have a meeting now can you tell me the time?",
        "make me laugh",
        "what is the capital of France?",
    ]

    print("=== Agent Runs ===\n")
    async with aiohttp.ClientSession(timeout=TIMEOUT) as session:
        for q in queries:
            print(f"Q: {q}")
            result = await agent(session, api_url, api_key, model, q)
            print(f"A: {result}\n")


if __name__ == "__main__":
    asyncio.run(main())