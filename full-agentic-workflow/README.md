# LangGraph Tool-Calling Chatbot

A conversational chatbot built with LangGraph that automatically decides when to call tools, wired with `ToolNode` and `tools_condition`.

---

## Run

```bash
python3 langgraph_agent.py
```

```
LangGraph Chatbot  (type 'exit' to quit)

You: What is 12 + 45?
Bot: 12 + 45 = 57.

You: Tell me a joke.
Bot: Why don't scientists trust atoms? Because they make up everything.

You: What time is it?
Bot: The current time is 2026-08-01 10:52:00.

You: Who is Ada Lovelace?
Bot: Ada Lovelace was a 19th-century mathematician regarded as the first computer programmer.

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

`tools_condition` routes to `tools` if the LLM emitted a tool call, otherwise straight to `END`.
After a tool runs its result is fed back into `chatbot` for a final reply.

---

## Tools

| Tool | Args | Description |
|------|------|-------------|
| `calculator` | `a: int, b: int` | Adds two integers |
| `current_time` | — | Returns current date and time |
| `random_joke` | — | Returns a random joke |

---

## How `bind_tools` works

```python
llm_with_tools = llm.bind_tools(tools)
```

`bind_tools` reads each tool's name, docstring, and type-hint schema and attaches them to the model. The LLM can then emit a tool call in its response instead of plain text, which `ToolNode` intercepts and executes automatically.

---

## Project structure

```
langgraph_agent.py
├── load_config()      reads .env
├── tools              calculator, current_time, random_joke
├── State              TypedDict with messages (append-only via add_messages)
├── build_graph()      wires chatbot → tools_condition → tools → chatbot
└── main()             chat loop with persistent message history
```