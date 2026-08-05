
"""
Usage:
    python3 chat_stream.py --mode=values
    python3 chat_stream.py --mode=updates
    python3 chat_stream.py --mode=messages
"""

import argparse
import datetime
import os
import random
import sys
from typing import Annotated, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode, tools_condition

from langfuse import Langfuse, get_client, propagate_attributes
from langfuse.langchain import CallbackHandler

load_dotenv()


def load_config() -> tuple[str, str, str]:
    required = {
        "api_key": "GEMINI_AI_API_KEY",
        "base_url": "GEMINI_BASE_URL",
        "version": "GEMINI_API_VERSION",
        "model": "GEMINI_MODEL",
    }
    values = {}
    for key, env in required.items():
        val = os.environ.get(env)
        if not val:
            print(f"[Error]: {env} is not set in the environment", file=sys.stderr)
            raise SystemExit(2)
        values[key] = val

    api_base = values["base_url"].rstrip("/") + "/" + values["version"].strip("/")
    return values["api_key"], api_base, values["model"]


def init_langfuse() -> Langfuse:
    public_key = os.environ.get("LANGFUSE_PUBLIC_KEY")
    secret_key = os.environ.get("LANGFUSE_SECRET_KEY")
    if not public_key or not secret_key:
        print("[Error]: LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY are not set", file=sys.stderr)
        raise SystemExit(2)

    Langfuse(
        public_key=public_key,
        secret_key=secret_key,
        host=os.environ.get("LANGFUSE_HOST", "http://localhost:3000"),
    )
    client = get_client()
    if not client.auth_check():
        print("[Warning]: Langfuse auth check failed — traces may not be delivered.", file=sys.stderr)
    return client


@tool
def calculator(a: int, b: int) -> int:
    """Add two integers and return the result."""
    return a + b


@tool
def current_time() -> str:
    """Return the current date and time as a string."""
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


@tool
def random_joke() -> str:
    """Return a random joke."""
    jokes = [
        "Why don't scientists trust atoms? Because they make up everything.",
        "Why did the scarecrow win an award? Because he was outstanding in his field.",
        "I told my computer I needed a break. Now it won't stop sending me Kit-Kat ads.",
    ]
    return random.choice(jokes)


TOOLS = [calculator, current_time, random_joke]


class State(TypedDict):
    messages: Annotated[list, add_messages]


def build_graph(api_key: str, api_url: str, model_name: str):
    llm = ChatOpenAI(
        model=model_name,
        openai_api_key=api_key,
        openai_api_base=f"{api_url}/openai",
        temperature=0,
        streaming=True,
    )
    llm_with_tools = llm.bind_tools(TOOLS)

    def chatbot(state: State) -> State:
        return {"messages": [llm_with_tools.invoke(state["messages"])]}

    builder = StateGraph(State)
    builder.add_node("chatbot", chatbot)
    builder.add_node("tools", ToolNode(TOOLS))
    builder.add_edge(START, "chatbot")
    builder.add_conditional_edges("chatbot", tools_condition)
    builder.add_edge("tools", "chatbot")
    return builder.compile(checkpointer=MemorySaver())


# --- one renderer per stream mode ------------------------------------------


def render_values(chunk) -> None:
    """chunk = the whole state: {"messages": [every message so far]}"""
    messages = chunk["messages"]
    last = messages[-1]
    print(f"[values] {len(messages)} messages, last={last.type}")
    if last.content:
        print(f"         {last.content}")


def render_updates(chunk) -> None:
    """chunk = {node_name: {"messages": [only what that node added]}}"""
    for node, payload in chunk.items():
        for msg in payload["messages"]:
            if getattr(msg, "tool_calls", None):
                for call in msg.tool_calls:
                    print(f"[updates] {node} -> calling {call['name']}({call['args']})")
            elif msg.type == "tool":
                print(f"[updates] {node} -> {msg.name} returned {msg.content}")
            elif msg.content:
                print(f"[updates] {node} -> {msg.content}")


def render_messages(chunk) -> None:
    """chunk = (message_chunk, metadata), one LLM token at a time"""
    msg, metadata = chunk
    if metadata.get("langgraph_node") != "chatbot":
        return
    if msg.content:
        print(msg.content, end="", flush=True)


RENDERERS = {
    "values": render_values,
    "updates": render_updates,
    "messages": render_messages,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="LangGraph chatbot with selectable stream mode.")
    parser.add_argument(
        "--mode",
        choices=list(RENDERERS),
        default="messages",
        help="LangGraph stream mode (default: messages)",
    )
    args = parser.parse_args()
    render = RENDERERS[args.mode]

    api_key, api_url, model_name = load_config()
    langfuse = init_langfuse()
    graph = build_graph(api_key, api_url, model_name)

    handler = CallbackHandler()
    user_id = os.environ.get("LANGFUSE_USER_ID", os.environ.get("USER", "local-user"))
    session_id = f"chat_{random.randint(100000, 999999)}"

    print(f"stream_mode={args.mode}  session={session_id}  (type 'exit' to quit)\n")

    try:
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

            config = {
                "configurable": {"thread_id": session_id},
                "recursion_limit": 10,
                "callbacks": [handler],
                "run_name": "chat-turn",
            }

            try:
                with propagate_attributes(
                    trace_name="chat-turn",
                    session_id=session_id,
                    user_id=user_id,
                    tags=["langgraph", "cli-chatbot"],
                    metadata={"model": model_name, "stream_mode": args.mode},
                ):
                    for chunk in graph.stream(
                        {"messages": [HumanMessage(content=user_input)]},
                        config=config,
                        stream_mode=args.mode,
                    ):
                        render(chunk)
            except Exception as exc:
                print(f"\n[Error]: {exc}", file=sys.stderr)

            print("\n")
    finally:
        langfuse.flush()
        langfuse.shutdown()


if __name__ == "__main__":
    main()