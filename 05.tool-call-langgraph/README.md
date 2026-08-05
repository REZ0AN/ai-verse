# Tool-Calling Agent - Basic Tool Information and Decision with Langraph @tool

A minimal tool-calling agent that uses the LLM to decide which tool to invoke — no LangChain agent executor, just raw tool schemas and a JSON decision loop.

---

## Run

```bash
python3 -W ignore tool-call-langgraph/tool_call.py
```

```
=== Tool Schemas ===

Tool:        calculator
Description: Add two integers and return the result.
...

=== Agent Runs ===

Q: would you please sum these 45, 31 and 34
  [LLM deciding tool for: 'would you please sum these 45, 31 and 34']
  [calling calculator({'a': 45, 'b': 31})]
A: 76

Q: I have a meeting now can you tell me the time?
  [LLM deciding tool for: 'I have a meeting now can you tell me the time?']
  [calling current_time({})]
A: 2026-08-01 10:52:00

Q: make me laugh
  [LLM deciding tool for: 'make me laugh']
  [calling random_joke({})]
A: Why don't scientists trust atoms? Because they make up everything.

Q: what is the capital of France?
  [LLM deciding tool for: 'what is the capital of France?']
A: Paris is the capital of France.
```

---

## How it works

```
  User query
      │
      ▼
  LLM  (reads tool schemas built from @tool decorators)
      │
      │  responds with one JSON object:
      │  {"tool": "calculator", "args": {"a": 45, "b": 31}}
      │  {"tool": null, "response": "Paris is the capital of France."}
      │
      ▼
  Agent
  ├─ tool found    → invoke tool with args → return result
  └─ tool is null  → return LLM response directly
```

---

## Tools

| Tool | Args | Description |
|------|------|-------------|
| `calculator` | `a: int, b: int` | Adds two integers |
| `current_time` | — | Returns current date and time |
| `random_joke` | — | Returns a random joke |

---

## How @tool becomes metadata

```python
@tool
def calculator(a: int, b: int) -> int:
    """Add two integers and return the result."""
    return a + b
```

LangChain's `@tool` decorator reads the function and produces:

```
name        ← function name  → "calculator"
description ← docstring      → "Add two integers and return the result."
schema      ← type hints     → {"a": {"type": "integer"}, "b": {"type": "integer"}}
```

This schema is injected into the system prompt so the LLM knows what tools exist and what arguments they expect.

---

## Known limitation

The `calculator` tool only accepts two integers. Queries like `"sum 45, 31 and 34"` will silently drop the third number since the LLM can only call one tool per turn with two arguments. A chained call approach (`add(add(45, 31), 34)`) is not yet implemented.
