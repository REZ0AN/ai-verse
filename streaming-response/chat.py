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


async def chat_completion_stream(
        session: aiohttp.ClientSession,
        api_url: str,
        api_key: str,
        model: str,
        messages: list[dict],
) -> None:
    url = f"{api_url}/openai/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    payload = {
        "model": model,
        "messages": messages,
        "stream": True,  
        "temperature": 0,
    }

    async with session.post(url, json=payload, headers=headers) as response:
        if response.status != 200:
            body = await response.json(content_type=None)
            detail = body.get("error", body) if isinstance(body, dict) else body
            raise RuntimeError(f"HTTP {response.status}: {detail}")

        print("Assistant:")

        # 2. read incrementally line by line
        async for raw_line in response.content:
            line = raw_line.decode("utf-8")

            # 3. SSE lines look like:  data: {...}   or   data: [DONE]
            if not line.startswith("data:"):
                continue

            data = line[len("data:"):].strip()

            # 6. stop signal
            if data == "[DONE]":
                break

            import json
            try:
                chunk = json.loads(data)
            except json.JSONDecodeError:
                continue

            # 4. extract delta content
            delta = chunk.get("choices", [{}])[0].get("delta", {})
            piece = delta.get("content")

            # 5. print immediately, no newline flush = True so that it appears immediately on terminal
            if piece:
                print(piece, end="", flush=True)

        print()  # newline after stream ends


async def main() -> None:
    api_key, api_url, model = load_config()

    prompt = " ".join(sys.argv[1:]).strip() or "Say hello and introduce yourself briefly."
    messages = [
        {"role": "system", "content": "You are a concise, helpful health assistant."},
        {"role": "user", "content": prompt},
    ]

    async with aiohttp.ClientSession(timeout=TIMEOUT) as session:
        try:
            await chat_completion_stream(session, api_url, api_key, model, messages)
        except aiohttp.ClientError as exc:
            sys.exit(f"Network error: {exc}")
        except RuntimeError as exc:
            sys.exit(f"API error: {exc}")


if __name__ == "__main__":
    asyncio.run(main())