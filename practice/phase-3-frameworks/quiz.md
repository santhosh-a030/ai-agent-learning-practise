# Quiz: AI Agentic Development -- Phase 3 (Frameworks)

## Q1: What are the 3 core components of a LangGraph `StateGraph`?

1. **State**: A `TypedDict` that all nodes share and can read/write. Uses `Annotated` types for merge strategies (e.g., `Annotated[list, add_messages]` appends instead of replacing).

2. **Nodes**: Functions that take state as input, do work, and return state updates. Nodes can call LLMs, execute tools, or run any Python logic.

3. **Edges**: Connections between nodes. Three types:
   - **Unconditional**: Always go from A to B (`add_edge("a", "b")`)
   - **Conditional**: Route based on state (`add_conditional_edges`)
   - **Entry point**: Where the graph starts (`set_entry_point`)

---

## Q2: How does LangGraph's `add_conditional_edges` work?

`add_conditional_edges` takes:
1. The source node name
2. A routing function that receives state and returns a string key
3. A mapping of key → destination node

```python
def route(state):
    if state["needs_tools"]:
        return "tools"
    return "end"

graph.add_conditional_edges("agent", route, {"tools": "tools", "end": END})
```

The routing function examines the current state and returns a string. That string maps to the next node. This enables branching workflows.

---

## Q3: What are the three process types in CrewAI?

1. **Sequential**: Tasks run one after another. Each task can access outputs of previous tasks via `context`. Best for: linear workflows (research → write → edit).

2. **Hierarchical**: A manager agent (powered by an LLM) delegates tasks to workers and coordinates. Best for: complex projects where task ordering isn't fixed.

3. **Parallel**: Independent tasks run simultaneously, results merged later. Best for: tasks with no dependencies (researching 3 different topics).

---

## Q4: In CrewAI, what's the difference between `allow_delegation=True` and `False`?

- **`allow_delegation=True`**: The agent can assign subtasks to other agents in the crew. For example, an editor agent might delegate revision back to the writer. The framework handles the inter-agent communication.

- **`allow_delegation=False`**: The agent works independently. It completes its task using only its own tools and doesn't interact with other agents.

Use `True` for agents that coordinate (managers, editors). Use `False` for focused workers (researcher, writer) to prevent unnecessary delegation loops.

---

## Q5: What is a "handoff" in the OpenAI Agents SDK?

A handoff is when one agent **transfers complete control** of the conversation to another agent. The receiving agent takes over with the full conversation context.

```python
triage_agent = Agent(
    name="Triage",
    handoffs=[billing_agent, technical_agent]  # Can hand off to these
)
```

When the triage agent decides a query is about billing, it hands off to `billing_agent`. The conversation continues seamlessly with the billing agent responding.

Key difference from tool calls: a tool call returns a result back to the same agent. A handoff completely transfers control -- the original agent is no longer active.

---

## Q6: What is Claude's "extended thinking" and why is it useful for agents?

Extended thinking gives Claude a "thinking budget" -- token space to reason step-by-step before generating its response. The thinking is visible in `thinking` blocks.

```python
response = client.messages.create(
    model="claude-sonnet-4-6-20250514",
    thinking={"type": "enabled", "budget_tokens": 10000},
    ...
)
```

**Why useful for agents:**
- Deep reasoning before deciding which tools to call
- Better handling of complex, multi-step problems
- Reduces errors on tasks requiring careful analysis (security review, debugging)
- The thinking blocks are visible for debugging (you can see Claude's reasoning)

Not all tasks need it -- simple tool routing doesn't benefit from 10K tokens of thinking.

---

## Q7: Compare the tool definition formats across OpenAI, Anthropic, and LangChain.

**OpenAI:**
```python
{"type": "function", "function": {"name": "search", "parameters": {...}}}
```

**Anthropic:**
```python
{"name": "search", "input_schema": {...}}
```

**LangChain (decorator):**
```python
@tool
def search(query: str) -> str:
    """Search description."""  # Docstring becomes description
    return result
```

LangChain's `@tool` decorator auto-generates the schema from the function signature and docstring. OpenAI wraps in `type: function`. Anthropic uses `input_schema` instead of `parameters`.

---

## Q8: What is a `GuardrailFunctionOutput` in the OpenAI Agents SDK?

It's the return type from guardrail functions. It contains:
- `output_info`: A Pydantic model with the check result
- `tripwire_triggered`: Boolean -- if `True`, the agent execution is blocked

```python
async def check_safety(ctx, agent, input_text):
    if is_unsafe(input_text):
        return GuardrailFunctionOutput(
            output_info=SafetyCheck(is_safe=False, reason="Blocked"),
            tripwire_triggered=True,  # Stops execution
        )
    return GuardrailFunctionOutput(
        output_info=SafetyCheck(is_safe=True, reason="OK"),
        tripwire_triggered=False,  # Allows execution
    )
```

Guardrails run before the agent processes input (InputGuardrail) or after it generates output (OutputGuardrail).

---

## Q9: When would you choose LangGraph over CrewAI, and vice versa?

**Choose LangGraph when:**
- You need fine-grained control over the workflow
- The flow has complex routing, loops, or conditional branches
- You need state persistence (checkpointing) for long-running tasks
- You want to visualize the workflow as a graph
- Single-agent workflows with complex logic

**Choose CrewAI when:**
- The task naturally maps to team roles (researcher, writer, editor)
- You want quick setup with minimal boilerplate
- Multi-agent collaboration is the primary need
- Sequential or hierarchical workflows are sufficient
- You don't need granular flow control

**Both work for:** simple multi-agent workflows. Choose based on mental model preference (graphs vs teams).

---

## Q10: How do you stream responses in the Anthropic SDK?

```python
with client.messages.stream(
    model="claude-sonnet-4-6-20250514",
    max_tokens=1024,
    messages=[{"role": "user", "content": "Explain AI agents"}],
) as stream:
    for text in stream.text_stream:
        print(text, end="", flush=True)
```

Key points:
- Use `client.messages.stream()` as a context manager
- Iterate over `stream.text_stream` for text chunks
- Use `flush=True` in print for real-time display
- Streaming doesn't work with tool use in the same call (you get the full response for tool calls)
- For agents, stream the final response but use non-streaming for intermediate tool-calling steps
