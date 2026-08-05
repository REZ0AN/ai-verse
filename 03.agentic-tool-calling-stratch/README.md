# WeatherBot — Agentic Tool Calling from Scratch

A terminal-based weather assistant powered by Gemini/Gemma via the OpenAI-compatible endpoint. Uses a ReAct agent loop (plan → action → observation → output) to fetch real-time weather from Open-Meteo, no weather API key required.

---

## Run

```bash
python weather_bot.py
```

```
WeatherBot  (type 'exit' to quit)

You: What is the weather in Dhaka?
  [calling get_weather_by_city('Dhaka')]
Bot: The weather in Dhaka is currently 33°C (feels like 37°C), partly cloudy, wind 12 km/h, humidity 78%.

You: exit
Bye!
```

---

## How it works

```
  You
  │  "What is the weather in Dhaka?"
  ▼
  Agent Loop
  │
  ├─ plan      {"type": "plan", "plan": "I need to fetch weather for Dhaka."}
  │
  ├─ action    {"type": "action", "function": "get_weather_by_city", "input": "Dhaka"}
  │               │
  │               ▼
  │            Tool: get_weather_by_city("Dhaka")
  │               │
  │               ├─ GET geocoding-api.open-meteo.com  →  lat, lon
  │               └─ GET api.open-meteo.com/v1/forecast  →  temp, wind, humidity
  │
  ├─ observation  {"type": "observation", "observation": "Dhaka, Bangladesh: 33°C ..."}
  │
  └─ output    {"type": "output", "output": "The weather in Dhaka is 33°C ..."}
  │
  ▼
  Bot: The weather in Dhaka is 33°C ...
```

---

## Weather API

Uses **Open-Meteo** — free, open-source, no API key, no sign-up.

Two endpoints are called per weather request:

```
GET https://geocoding-api.open-meteo.com/v1/search?name=<city>
    → resolves city name to latitude / longitude

GET https://api.open-meteo.com/v1/forecast?latitude=...&longitude=...
    → returns temperature, feels-like, wind, humidity, weather code
```

---

## Project structure

```
weather_bot.py
├── load_config()            reads .env
├── get_weather_by_city()    tool — geocode + fetch weather
├── TOOLS {}                 tool registry
├── SYSTEM_PROMPT            ReAct instructions for the model
├── parse_step()             parses model JSON, handles multi-line responses
├── call_llm()               POST to Gemini OpenAI-compat endpoint
└── main()                   user input loop + agent loop
```