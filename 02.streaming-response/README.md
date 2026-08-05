# Streaming Response

A minimal async streaming CLI for Gemini via the OpenAI-compatible endpoint.

---

## Run

```bash
# default prompt
python ./streaming-response/chat.py

# custom prompt
python ./streaming-response/chat.py "What are the symptoms of dehydration?"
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
  │  { "model": "gemini-2.5-flash", "messages": [...], "stream": true }
  ▼
  Gemini API
  │  authenticates key, routes to model
  ▼
  Tokenizer
  │  splits text into token IDs
  │  "What" "are" "the" "symp" "toms" ...
  ▼
  Tokens
  │  [ 1423, 526, 279, 13388, 7881, ... ]
  ▼
  Model
  │  processes token embeddings through transformer layers
  │  (thinks internally → reasoning tokens, hidden from output)
  ▼
  Generate token  →  SSE chunk  →  data: {"choices":[{"delta":{"content":"Dehy"}}]}
  ▼
  Generate token  →  SSE chunk  →  data: {"choices":[{"delta":{"content":"dration"}}]}
  ▼
  Generate token  →  SSE chunk  →  data: {"choices":[{"delta":{"content":" symptoms"}}]}
  ▼
  Generate token  →  SSE chunk  →  data: [DONE]
  ▼
  HTTP Response  (streaming)
  │  each chunk decoded → delta.content extracted → <thought> blocks stripped
  ▼
  Application
     prints each piece immediately as it arrives
```

---