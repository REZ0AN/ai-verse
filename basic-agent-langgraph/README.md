```markdown
# Basic LangGraph Agent

The smallest possible LangGraph graph — one node, one state, one edge.

---

## Run

```bash
python3 -W ignore basic-agent-langgraph/basic.py
```

```
Hello from node! Got message: Hi
Final state: {'message': 'Processed: Hi'}
```

---

## How it works

```
START
  ↓
hello_node()
  │  receives state
  │  does work
  │  returns state
  ↓
END
```

State is a plain TypedDict passed through every node:

```python
class State(TypedDict):
    message: str
```

A node receives state, does work, and returns updated state:

```python
def hello_node(state: State) -> State:
    return {"message": f"Processed: {state['message']}"}
```

The graph wires nodes together with edges and runs on `.invoke()`:

```python
graph.invoke({"message": "Hi"})
```
```