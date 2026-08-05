import os
import random
import datetime
import sys
import threading
from dotenv import load_dotenv
from typing import Annotated
import re
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.checkpoint.memory import MemorySaver
from langgraph.prebuilt import ToolNode, tools_condition
from typing import TypedDict

# --- Langfuse (Python SDK v4) ---
from langfuse import Langfuse, get_client, propagate_attributes
from langfuse.langchain import CallbackHandler

load_dotenv()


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


def init_langfuse() -> Langfuse:
    """Initialise the global Langfuse client and verify credentials."""
    public_key = os.environ.get("LANGFUSE_PUBLIC_KEY")
    secret_key = os.environ.get("LANGFUSE_SECRET_KEY")

    if not public_key or not secret_key:
        print(
            "[Error]: LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY are not set in the environment",
            file=sys.stderr,
        )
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


tools = [calculator, current_time, random_joke]


class State(TypedDict):
    messages: Annotated[list, add_messages]


def build_graph(api_key: str, api_url: str, model_name: str):

    llm = ChatOpenAI(
        model=model_name,
        openai_api_key=api_key,
        openai_api_base=f"{api_url}/openai",
        temperature=0,
    )
    llm_with_tools = llm.bind_tools(tools)

    def chatbot(state: State) -> State:
        return {"messages": [llm_with_tools.invoke(state["messages"])]}

    tool_node = ToolNode(tools)

    builder = StateGraph(State)

    builder.add_node("chatbot", chatbot)
    builder.add_node("tools", tool_node)

    builder.add_edge(START, "chatbot")
    builder.add_conditional_edges("chatbot", tools_condition)  # → tools or END
    builder.add_edge("tools", "chatbot")

    return builder.compile(checkpointer=MemorySaver())


def main() -> None:
    thread_id = threading.get_ident()
    chat_id = f"chat_{thread_id}_{random.randint(1000, 9999)}"

    api_key, api_url, model_name = load_config()
    langfuse = init_langfuse()
    graph = build_graph(api_key, api_url, model_name)

    # One handler instance is reused for the whole process.
    langfuse_handler = CallbackHandler()
    user_id = os.environ.get("LANGFUSE_USER_ID", os.environ.get("USER", "local-user"))

    print("LangGraph Chatbot  (type 'exit' to quit)\n")

    try:
        while True:
            try:
                user_input = input(f"({chat_id}) - You: ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nBye!")
                break

            if user_input.lower() in {"exit", "quit"}:
                print("Bye!")
                break
            if not user_input:
                continue

            config = {
                "configurable": {
                    "thread_id": chat_id,
                },
                "recursion_limit": 10,
                "callbacks": [langfuse_handler],
                "run_name": "chat-turn",
            }

            try:
                # chat_id doubles as the Langfuse session id, so the LangGraph
                # thread and the Langfuse session line up one-to-one.
                with propagate_attributes(
                    trace_name="chat-turn",
                    session_id=chat_id,
                    user_id=user_id,
                    tags=["langgraph", "cli-chatbot"],
                    metadata={"model": model_name},  # dict[str, str], values <= 200 chars
                ):
                    result = graph.invoke(
                        {"messages": [HumanMessage(content=user_input)]},
                        config=config,
                    )
            except Exception as exc:  # keep the REPL alive on a failed turn
                print(f"[Error]: {exc}\n", file=sys.stderr)
                continue

            raw = result["messages"][-1].content or ""
            reply = re.sub(r"<thought>.*?</thought>", "", raw, flags=re.DOTALL).strip()

            print(f"Bot: {reply}\n")
    finally:
        # Traces are batched in a background thread — make sure they leave the process.
        langfuse.flush()
        langfuse.shutdown()


if __name__ == "__main__":
    main()