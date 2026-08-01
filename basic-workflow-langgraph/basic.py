from typing import TypedDict
from langgraph.graph import StateGraph, START, END


class State(TypedDict):
    message: str


def hello_node(state: State) -> State:
    print(f"Hello from node! Got message: {state['message']}")
    return {"message": f"Processed: {state['message']}"}


builder = StateGraph(State)
builder.add_node("hello", hello_node)
builder.add_edge(START, "hello")
builder.add_edge("hello", END)

graph = builder.compile()

result = graph.invoke({"message": "Hi"})
print(f"Final state: {result}")