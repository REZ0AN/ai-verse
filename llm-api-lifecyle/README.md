# LLM API - LifeCycle

A minimal async CLI for Gemini via the OpenAI-compatible endpoint to understand the LifeCycle of an LLM API call.

---

## Run

```bash
# default prompt
python llm-api-lifecycle/chat.py

# custom prompt
python llm-api-lifecycle/chat.py "What are the symptoms of dehydration?"
```

---

## LLM API Lifecycle

```
  User
  │  "What are the symptoms of dehydration?"
  ▼
  Messages
  │  [ { role: system, content: "You are a helpful health assistant." },
  │    { role: user,   content: "What are the symptoms of dehydration?" } ]
  ▼
  HTTP Request
  │  POST /v1beta/openai/chat/completions
  │  Authorization: Bearer <GEMINI_AI_API_KEY>
  │  { "model": "gemma-4-26b-a4b-it", "messages": [...] }
  ▼
  Gemini API
  │  authenticates key, routes to model
  ▼
  Tokenizer
  │  splits text into token IDs
  │  "What" "are" "the" "symp" "toms" ...
  ▼
  Tokens  (prompt_tokens: 24)
  │  [ 1423, 526, 279, 13388, 7881, ... ]
  ▼
  Model
  │  processes token embeddings through transformer layers
  │  (thinks internally → reasoning tokens, hidden from output)
  ▼
  Generate token  →  "Dehy"
  ▼
  Generate token  →  "dration"
  ▼
  Generate token  →  "symptoms"
  ▼
  Generate token  →  ...  (repeats until EOS or max_tokens)
  ▼
  HTTP Response
  │  200 OK
  │  {
  │    "choices": [ { "message": { "content": "Dehydration symptoms..." } } ],
  │    "usage": {
  │      "prompt_tokens":     24,
  │      "completion_tokens": 210,
  │      "total_tokens":      860   ← includes 626 reasoning tokens
  │    }
  │  }
  ▼
  Application  (report())
     prints assistant reply + token breakdown
```

---

## Token note

`gemma-4-26b-a4b-it` thinks before answering. Reasoning tokens are **not** shown in
the reply but **are** billed at the output rate. `completion_tokens` alone
understates your cost, use `completion + reasoning` for accurate accounting.

To reduce thinking (and cost), add to the payload in `chat_completion()`:

```python
payload["reasoning_effort"] = "low"   # or "none" on Flash
```