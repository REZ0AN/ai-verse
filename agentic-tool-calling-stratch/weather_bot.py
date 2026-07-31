import os
import json
import asyncio
import aiohttp
import sys
from dotenv import load_dotenv
from typing import Optional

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


async def get_weather_by_city(session: aiohttp.ClientSession, city: str) -> str:
    # Step 1 — geocode
    geo_url = "https://geocoding-api.open-meteo.com/v1/search"
    async with session.get(geo_url, params={"name": city, "count": 1}) as r:
        geo = await r.json()

    results = geo.get("results")
    if not results:
        return f"City '{city}' not found."

    lat     = results[0]["latitude"]
    lon     = results[0]["longitude"]
    name    = results[0].get("name", city)
    country = results[0].get("country", "")

    # Step 2 — current weather
    wx_url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude":        lat,
        "longitude":       lon,
        "current_weather": "true",
        "hourly":          "relative_humidity_2m,apparent_temperature",
        "forecast_days":   "1",
        "timezone":        "auto",
    }
    async with session.get(wx_url, params=params) as r:
        wx = await r.json()

    cw   = wx["current_weather"]
    temp = cw["temperature"]
    wind = cw["windspeed"]
    code = cw["weathercode"]

    humidity   = wx["hourly"]["relative_humidity_2m"][0]
    feels_like = wx["hourly"]["apparent_temperature"][0]

    weather_desc = {
        0: "Clear sky", 1: "Mainly clear", 2: "Partly cloudy", 3: "Overcast",
        45: "Foggy", 48: "Icy fog",
        51: "Light drizzle", 53: "Drizzle", 55: "Heavy drizzle",
        61: "Slight rain", 63: "Rain", 65: "Heavy rain",
        71: "Slight snow", 73: "Snow", 75: "Heavy snow",
        80: "Slight showers", 81: "Showers", 82: "Violent showers",
        95: "Thunderstorm", 99: "Thunderstorm with hail",
    }.get(code, f"Code {code}")

    return (
        f"{name}, {country}: {temp}°C (feels like {feels_like}°C), "
        f"{weather_desc}, wind {wind} km/h, humidity {humidity}%"
    )


TOOLS = {
    "get_weather_by_city": get_weather_by_city,
}

SYSTEM_PROMPT = """
You are a Weather Assistant. You MUST always respond with a single valid JSON object and nothing else. No explanation, no markdown, no extra text. Just JSON.

You have one tool:
  get_weather_by_city(city: str) -> str

You follow this exact sequence:
  {"type": "plan",   "plan": "<reasoning>"}
  {"type": "action", "function": "get_weather_by_city", "input": "<city>"}
  {"type": "output", "output": "<reply to user>"}

Rules:
- One JSON object per response. Nothing before or after it.
- When you see {"type": "system", "instruction": "Now perform the action."} → respond with an action JSON.
- When you see {"type": "observation", ...} followed by {"type": "system", "instruction": "Now output the result to the user."} → respond with an output JSON.
- For greetings or non-weather questions, respond directly with {"type": "output", "output": "..."}.

Example:
  User: {"type": "user", "user": "Weather in Dhaka?"}
  You:  {"type": "plan", "plan": "I need to fetch weather for Dhaka."}
  User: {"type": "system", "instruction": "Now perform the action."}
  You:  {"type": "action", "function": "get_weather_by_city", "input": "Dhaka"}
  User: {"type": "observation", "observation": "Dhaka: 33°C ..."}
  User: {"type": "system", "instruction": "Now output the result to the user."}
  You:  {"type": "output", "output": "The weather in Dhaka is 33°C."}
""".strip()


def parse_step(raw: str) -> Optional[dict]:
    # strip thought tags
    raw = raw.split("</thought>")[-1].strip()

    # strip markdown code fences
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
        raw = raw.strip()

    if not raw:
        return None

    # model sometimes returns multiple JSON objects separated by newlines
    # take the last non-empty line that parses as a dict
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

async def call_llm(
    session: aiohttp.ClientSession,
    api_url: str,
    api_key: str,
    model: str,
    history: list,
) -> str:
    url = f"{api_url}/openai/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type":  "application/json",
    }
    payload = {
        "model":           model,
        "messages":        history,
        "temperature":     0,
        "response_format": {"type": "json_object"},
    }
    async with session.post(url, json=payload, headers=headers) as r:
        body = await r.json(content_type=None)
        if r.status != 200:
            detail = body.get("error", body) if isinstance(body, dict) else body
            raise RuntimeError(f"HTTP {r.status}: {detail}")

    return body.get("choices", [])[0].get("message", {}).get("content") or ""


async def main() -> None:
    api_key, api_base_url_versioned, model = load_config()
    api_url = api_base_url_versioned

    history = [{"role": "system", "content": SYSTEM_PROMPT}]

    print("WeatherBot  (type 'exit' to quit)\n")

    async with aiohttp.ClientSession(timeout=TIMEOUT) as session:
        while True:
            try:
                user_input = input("You: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nBye!")
                break

            if user_input.lower() in {"exit", "quit"}:
                print("Bye!")
                break
            if not user_input:
                continue

            history.append({"role": "user", "content": json.dumps({"type": "user", "user": user_input})})

            # agent loop
            MAX_RETRIES = 3
            while True:
                step = None
                for attempt in range(MAX_RETRIES):
                    try:
                        raw = await call_llm(session, api_url, api_key, model, history)
                    except RuntimeError as exc:
                        print(f"[LLM error]: {exc}")
                        raw = ""
                        break
                    step = parse_step(raw)
                    if step is not None:
                        break
                    print(f"[Retry {attempt + 1}]: {repr(raw)}")

                if step is None:
                    print("[Error]: model failed to return valid JSON after retries")
                    break

                kind = step.get("type")

                # strip thought tags before storing in history
                clean = raw.split("</thought>")[-1].strip()

                if kind == "plan":
                    history.append({"role": "assistant", "content": clean})
                    # tell Gemma explicitly what to do next
                    history.append({
                        "role": "user",
                        "content": json.dumps({"type": "system", "instruction": "Now perform the action."})
                    })
                    
                elif kind == "action":
                    history.append({"role": "assistant", "content": clean})
                    fn   = step.get("function")
                    city = step.get("input", "")

                    if fn not in TOOLS:
                        obs = f"Unknown tool: {fn}"
                    else:
                        print(f"  [calling {fn}({city!r})]")
                        obs = await TOOLS[fn](session, city)

                    observation = json.dumps({"type": "observation", "observation": obs})
                    history.append({"role": "user", "content": observation})

                elif kind == "output":
                    history.append({"role": "assistant", "content": clean})
                    print(f"Bot: {step.get('output', '')}\n")
                    break

                else:
                    print(f"Bot: {raw}\n")
                    break


if __name__ == "__main__":
    asyncio.run(main())