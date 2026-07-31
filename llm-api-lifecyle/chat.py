import os
import aiohttp
import asyncio
import sys
from dotenv import load_dotenv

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

async def chat_completion (
        session: aiohttp.ClientSession,
        api_url: str,
        api_key: str,
        model: str,
        messages: list[dict],
) -> dict :
    url = f"{api_url}/openai/chat/completions"
    headers = {
        "Authorization" : f"Bearer {api_key}",
        "Content-Type" : "application/json",
    }
    payload = {
        "model":model,
        "messages": messages,
        "temperature": 0,
    }

    async with session.post(url, json=payload, headers=headers) as response :
        body = await response.json(content_type=None)
        if response.status !=200:
            detail = body.get("error",body) if isinstance(body,dict) else body 
            raise RuntimeError(f"HTTP {response.status}: {detail}")
        return body


def report(body: dict) -> None: 
    choices = body.get("choices", [])
    if not choices:
        raise RuntimeError("No choices returned")

    content = choices[0]["message"]["content"]
    if "</thought>" in content:
        content = content.split("</thought>", 1)[1]
        
    usage = body.get("usage") or {}

    usage = body.get("usage") or {}
    prompt     = usage.get("prompt_tokens") or 0
    completion = usage.get("completion_tokens") or 0
    total      = usage.get("total_tokens") or 0
    reasoning  = max(0, total - prompt - completion)
 
    print("Assistant:")
    print(content.strip())
    print()
    print("Token usage")
    print(f"  Prompt tokens:             {prompt}")
    print(f"  Completion tokens:         {completion}")
    print(f"  Total tokens:              {total}")
    print(f"  Internal reasoning tokens: {reasoning}")
    print(f"  Billed as input:           {prompt}")
    print(f"  Billed as output:          {completion + reasoning}")

async def main() -> None:
    api_key, api_url, model = load_config()
 
    prompt = " ".join(sys.argv[1:]).strip() or "Say hello and introduce yourself briefly."
    messages = [
        {"role": "system", "content": "You are a concise, helpful health assistant."},
        {"role": "user", "content": prompt},
    ]
 
    async with aiohttp.ClientSession(timeout=TIMEOUT) as session:
        try:
            body = await chat_completion(session, api_url, api_key, model, messages)
        except aiohttp.ClientError as exc:
            sys.exit(f"Network error: {exc}")
        except RuntimeError as exc:
            sys.exit(f"API error: {exc}")
 
    report(body)
 
 
if __name__ == "__main__":
    asyncio.run(main())