# LangGraph Streaming Chatbot

A simple CLI chatbot built with **LangGraph**, **LangChain**, **OpenAI-compatible APIs (Gemini)**, and **Langfuse**. It demonstrates the three different LangGraph streaming modes:

* `values` – Streams the entire graph state after each node execution.
* `updates` – Streams updates produced by each node.
* `messages` – Streams LLM tokens as they are generated.

## Features

* Interactive command-line chatbot
* LangGraph state management with checkpointing
* Tool calling

  * Calculator
  * Current time
  * Random joke
* Streaming responses
* Langfuse tracing and observability

---

## Running

### Stream entire graph state

```bash
python3 chat_stream.py --mode=values
```

### Stream node updates

```bash
python3 chat_stream.py --mode=updates
```

### Stream LLM tokens (ChatGPT-like)

```bash
python3 chat_stream.py --mode=messages
```

`messages` is the default mode:

```bash
python3 chat_stream.py
```

---

## Example

```text
$ python3 chat_stream.py --mode=messages

You: What time is it?

The current time is 2026-08-06 03:20:51
```

---

## Stream Modes

### `messages`

Streams tokens as they are generated.

```text
Hello...
How can I help you today?
```

---

### `updates`

Shows what each node is doing.

```text
[updates] chatbot -> calling current_time({})
[updates] tools -> current_time returned 2026-08-06 03:20:51
[updates] chatbot -> The current time is 2026-08-06 03:20:51
```

---

### `values`

Shows the graph state after every step.

```text
[values] 2 messages, last=ai
The current time is ...
```

---