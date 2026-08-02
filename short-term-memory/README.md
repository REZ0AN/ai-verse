# Short Term Memory - MemorySaver (LangGraph)

A conversational chatbot built with LangGraph that remembers the full conversation across turns using `MemorySaver`.

---

## Run

```bash
python3 short-term-memory/memorysaver_langgraph.py
```

```
LangGraph Chatbot  (type 'exit' to quit)

You: Hi I'm Rez
Bot: Hi Rez! How can I help you today?

You: Can you sum 10 and 20?
Bot: The sum of 10 and 20 is 30.

You: What tool did you use?
Bot: I used the calculator tool.

You: Who am I?
Bot: You are Rez!

You: exit
Bye!
```

---

## Graph

```
START
  ↓
chatbot          ← LLM with bound tools
  ↓
tools_condition
 ↙           ↘
tools         END
  ↓
chatbot
```

`tools_condition` routes to `tools` if the LLM emitted a tool call, otherwise to `END`.
After a tool runs, its result is fed back into `chatbot` for a final reply.

---

## How MemorySaver works

Without a checkpointer, each `graph.invoke()` starts fresh — no memory of previous turns.

`MemorySaver` stores the full message state under a `thread_id` key.
On every invoke, LangGraph loads that state, appends the new messages, and saves it back.

```
Turn 1:  invoke(["Hi I'm Rez"])           → saves 2 messages
Turn 2:  invoke(["Sum 10 and 20"])        → loads 2, saves 4 messages
Turn 3:  invoke(["What tool did you use?"]) → loads 4, saves 6 messages
Turn 4:  invoke(["Who am I?"])            → loads 6, knows you are Rez
```

The `thread_id` is generated once per session and reused across all turns:

```python
chat_id = f"chat_{threading.get_ident()}_{random.randint(1000, 9999)}"
```

---

## Tools

| Tool | Args | Description |
|------|------|-------------|
| `calculator` | `a: int, b: int` | Adds two integers |
| `current_time` | — | Returns current date and time |
| `random_joke` | — | Returns a random joke |

---

## Recursion limit

Each tool call adds hops to the graph: `chatbot → tools → chatbot`.
The `recursion_limit` caps how many hops are allowed per invoke to prevent infinite loops:

```python
config = {
    "configurable": {"thread_id": chat_id},
    "recursion_limit": 10,
}
```

Set too low and it errors mid-turn. Set too high and a looping model hangs for minutes.
10 is a safe default for single tool calls.
