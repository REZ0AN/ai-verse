# LangGraph Chatbot + Langfuse (local)

A CLI chatbot built on LangGraph with tool calling and conversation memory,
traced end-to-end by a self-hosted Langfuse instance running on your machine.

## Requirements

- Python 3.11+ (the Langfuse LangChain integration requires it)
- git, Docker, and Docker Compose

## 1. Run Langfuse locally

```bash
git clone https://github.com/langfuse/langfuse.git
cd langfuse
docker compose up -d
```

Wait until `langfuse-web-1` logs `Ready` (roughly 2–3 minutes on first start),
then open <http://localhost:3000>.

The stack is the web app, a worker, Postgres, ClickHouse, Redis, and MinIO.
Give Docker at least 4 GB of memory or ClickHouse will be OOM-killed on boot.

**Port 3000 already in use?** Remap it in `docker-compose.yml` (e.g. `3030:3000`)
and use the new port everywhere below.

**Before exposing this beyond localhost**, replace every secret marked
`# CHANGEME` in `docker-compose.yml`.

## 2. Create a project and keys

1. Sign up at <http://localhost:3000>. This account lives only in your local
   instance — it is not a Langfuse Cloud account.
2. Create an **Organization**, then a **Project** inside it.
3. **Settings → API Keys → Create new API keys**. Copy both; the secret key is
   shown once.

## 3. Configure the app


`.env` in the project root:

```dotenv
# Model (OpenAI-compatible Gemini endpoint)
GEMINI_AI_API_KEY=...
GEMINI_BASE_URL=https://generativelanguage.googleapis.com
GEMINI_API_VERSION=v1beta
GEMINI_MODEL=gemini-2.0-flash

# Langfuse
LANGFUSE_PUBLIC_KEY=pk-lf-...
LANGFUSE_SECRET_KEY=sk-lf-...
LANGFUSE_HOST=http://localhost:3000
LANGFUSE_USER_ID=local-user      # optional
```

## 4. Run

```bash
python3 agent-observer/langfuse_agent.py 
```

Each run prints a `chat_id` in the prompt. Send a message, then open
**Tracing → Traces** in the Langfuse UI: you should see a `chat-turn` trace with
the `chatbot` node, the LLM generation (with token counts), and any tool calls
nested beneath it.

## Sessions and threads

The `chat_id` does double duty:

- it is the LangGraph `thread_id`, so `MemorySaver` replays prior turns back to
  the model
- it is the Langfuse `session_id`, so every turn of the run groups under one
  entry in **Tracing → Sessions**

One conversation in the UI is therefore exactly the conversation the model saw.

Note that `chat_id` is derived from the thread identity plus a 4-digit random
suffix. Since the thread id is constant within a process, the entropy is all in
those four digits — a collision across runs would silently merge two
conversations into one session *and* one checkpointer thread. Swap in
`uuid.uuid4().hex[:8]` if that matters to you.

## How the integration works

| Step | Code | Purpose |
|---|---|---|
| Init | `Langfuse(...)` + `get_client()` | Configures the global client |
| Verify | `client.auth_check()` | Fails loudly on bad keys instead of dropping traces |
| Trace | `"callbacks": [CallbackHandler()]` in the run config | LangGraph propagates the handler to every node, LLM call, and tool |
| Attributes | `with propagate_attributes(...)` | Attaches session id, user id, tags, and model metadata |
| Shutdown | `flush()` + `shutdown()` in `finally` | Export is batched on a background thread; a Ctrl-C would otherwise drop the last traces |

No per-tool instrumentation is needed — the callback rides the LangChain
callback chain down through the graph.

The `graph.invoke` call is wrapped in a `try/except` so one failed turn does not
kill the REPL. This matters with `recursion_limit: 10`: a model that loops on
tool calls raises `GraphRecursionError`. The exception still reaches the callback
handler and is recorded on the trace before being caught.

## SDK version note

This targets **Python SDK v4** (rewritten and released March 2026). Two
differences from older tutorials:

- Session and user ids go through `propagate_attributes()`, not
  `metadata={"langfuse_session_id": ...}` in the run config.
- `CallbackHandler(update_trace=...)` was removed and now raises `TypeError`.

## Troubleshooting

| Symptom | Cause |
|---|---|
| `ModuleNotFoundError: Please install langchain` on import | Known incompatibility with LangChain 1.x — the integration still imports legacy `langchain.callbacks.base`. Install the `langchain` meta-package alongside `langchain-core`. |
| Auth check warning at startup | Key/host mismatch — verify the port matches your compose mapping. |
| Traces appear but cost is blank | Custom model. Define a price for `GEMINI_MODEL` under project **Settings → Models**. |
| `GraphRecursionError` in the console | Tool-call loop hit `recursion_limit: 10`. The trace shows the repeated node. |
| No traces at all | Container not ready, or the process exited before `flush()`. |

## Managing the stack

```bash
docker compose down              # stop (keeps data)
docker compose down -v           # stop and delete all traces
docker compose up --pull always  # upgrade
```

Conversation memory is in-process only — `MemorySaver` is not persisted, so
history is gone when the script exits. Swap in a SQLite or Postgres checkpointer
if you want threads to survive restarts.