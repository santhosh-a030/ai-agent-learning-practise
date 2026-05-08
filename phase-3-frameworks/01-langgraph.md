# 01: LangGraph

## Overview

LangGraph is a framework for building stateful, multi-step agent applications as graphs. Built on top of LangChain, it represents agent workflows as directed graphs where nodes are actions (LLM calls, tool executions) and edges define the flow between them. LangGraph gives you fine-grained control over agent behavior, supports cycles (loops), conditional routing, persistence, and human-in-the-loop patterns. It's one of the most popular frameworks for production agent systems.

## Key Concepts

- **StateGraph**: A graph where nodes share and modify a common state object
- **Nodes**: Functions that process and modify state (LLM calls, tool execution, logic)
- **Edges**: Connections between nodes (unconditional, conditional, or entry points)
- **State**: A typed dictionary that flows through the graph and accumulates data
- **Conditional Edges**: Route to different nodes based on state values
- **Checkpointing**: Save and restore graph state for persistence and human-in-the-loop

## Explanation

### Why LangGraph?

Plain agent loops (like ReAct) work for simple cases, but complex agents need:
- **Explicit control flow**: Define exactly how the agent moves between steps
- **State management**: Track data across multiple steps reliably
- **Cycles**: Allow the agent to loop (e.g., retry, reflect, iterate)
- **Persistence**: Save state mid-execution and resume later
- **Visibility**: See exactly where the agent is in its workflow

LangGraph provides all of this through a graph abstraction.

### Graph Architecture

```
         ┌─────────────┐
         │   START      │
         └──────┬───────┘
                │
         ┌──────▼───────┐
         │   Agent       │  (LLM decides what to do)
         │   (node)      │
         └──────┬───────┘
                │
         ┌──────▼───────┐     ┌──────────────┐
         │  Should use   │─YES─▶  Tool Node   │
         │  tools?       │     │  (execute)   │
         │  (cond. edge) │     └──────┬───────┘
         └──────┬───────┘            │
                │ NO                  │
         ┌──────▼───────┐            │
         │    END        │◀───────────┘
         └──────────────┘
```

### Core Components

**1. State**: A TypedDict that all nodes can read and write:
```python
from typing import TypedDict, Annotated
from langgraph.graph.message import add_messages

class AgentState(TypedDict):
    messages: Annotated[list, add_messages]  # Chat messages (auto-appended)
    current_step: str
    results: dict
```

**2. Nodes**: Functions that take state, do work, and return updated state:
```python
def agent_node(state: AgentState) -> dict:
    # Call LLM, return state updates
    response = llm.invoke(state["messages"])
    return {"messages": [response]}
```

**3. Edges**: Connect nodes together:
```python
graph.add_edge("agent", "tools")           # Always go from agent to tools
graph.add_conditional_edges("agent", route) # Conditionally route
```

### LangGraph vs Plain Loops

| Feature | Plain Loop | LangGraph |
|---------|-----------|-----------|
| Flow control | if/else in a while loop | Graph edges |
| State | Variables in scope | Typed state dict |
| Persistence | Manual | Built-in checkpointing |
| Visualization | None | Graph rendering |
| Human-in-loop | Custom implementation | Built-in interrupt |
| Debugging | Print statements | State inspection at any node |

## Example

```python
# pip install langgraph langchain-openai

from typing import TypedDict, Annotated, Literal
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage
from dotenv import load_dotenv

load_dotenv()

# ============================================================
# Step 1: Define Tools
# ============================================================

@tool
def search(query: str) -> str:
    """Search for information on a topic."""
    data = {
        "python": "Python is a high-level programming language known for its readability.",
        "javascript": "JavaScript is the language of the web, running in browsers and Node.js.",
        "rust": "Rust is a systems programming language focused on safety and performance.",
        "go": "Go (Golang) is a statically typed language by Google, great for concurrency.",
    }
    for key, value in data.items():
        if key in query.lower():
            return value
    return f"No results for: {query}"

@tool
def calculate(expression: str) -> str:
    """Calculate a mathematical expression."""
    try:
        return str(eval(expression))
    except Exception as e:
        return f"Error: {e}"

@tool
def get_current_date() -> str:
    """Get the current date."""
    from datetime import date
    return str(date.today())

tools = [search, calculate, get_current_date]

# ============================================================
# Step 2: Define State
# ============================================================

class AgentState(TypedDict):
    messages: Annotated[list, add_messages]

# ============================================================
# Step 3: Define Nodes
# ============================================================

# Initialize LLM with tools
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
llm_with_tools = llm.bind_tools(tools)

def agent(state: AgentState) -> dict:
    """The agent node: calls the LLM to decide what to do."""
    messages = state["messages"]
    response = llm_with_tools.invoke(messages)
    return {"messages": [response]}

# Use LangGraph's built-in ToolNode for automatic tool execution
tool_node = ToolNode(tools)

# ============================================================
# Step 4: Define Routing Logic
# ============================================================

def should_continue(state: AgentState) -> Literal["tools", "end"]:
    """Decide whether to use tools or end."""
    last_message = state["messages"][-1]

    # If the LLM made tool calls, route to tools
    if last_message.tool_calls:
        return "tools"

    # Otherwise, we're done
    return "end"

# ============================================================
# Step 5: Build the Graph
# ============================================================

# Create the graph
workflow = StateGraph(AgentState)

# Add nodes
workflow.add_node("agent", agent)
workflow.add_node("tools", tool_node)

# Set entry point
workflow.set_entry_point("agent")

# Add edges
workflow.add_conditional_edges(
    "agent",
    should_continue,
    {
        "tools": "tools",   # If tools needed, go to tool node
        "end": END,          # If done, end
    }
)

# After tools execute, always go back to agent
workflow.add_edge("tools", "agent")

# Compile the graph
app = workflow.compile()

# ============================================================
# Step 6: Run the Agent
# ============================================================

def run_agent(question: str):
    """Run the LangGraph agent."""
    print(f"\nQuestion: {question}")
    print("-" * 50)

    initial_state = {
        "messages": [
            SystemMessage(content="You are a helpful research assistant. Use tools when needed."),
            HumanMessage(content=question),
        ]
    }

    # Stream the execution to see each step
    for event in app.stream(initial_state, stream_mode="values"):
        last_msg = event["messages"][-1]

        if hasattr(last_msg, 'tool_calls') and last_msg.tool_calls:
            for tc in last_msg.tool_calls:
                print(f"  [Tool Call] {tc['name']}({tc['args']})")

        elif last_msg.type == "tool":
            print(f"  [Tool Result] {last_msg.content[:100]}")

        elif last_msg.type == "ai" and last_msg.content:
            print(f"  [Agent] {last_msg.content}")

    return event["messages"][-1].content


# ============================================================
# Advanced: Custom Multi-Node Graph
# ============================================================

class ResearchState(TypedDict):
    messages: Annotated[list, add_messages]
    research_topic: str
    research_data: list
    analysis: str
    report: str
    step: str

def research_node(state: ResearchState) -> dict:
    """Gather research data."""
    topic = state.get("research_topic", "")
    response = llm.invoke([
        SystemMessage(content="You are a researcher. Provide 3 key facts about the topic."),
        HumanMessage(content=f"Research: {topic}")
    ])
    return {
        "research_data": [response.content],
        "step": "analyze",
        "messages": [response]
    }

def analyze_node(state: ResearchState) -> dict:
    """Analyze research data."""
    data = state.get("research_data", [])
    response = llm.invoke([
        SystemMessage(content="You are an analyst. Provide insights from this research data."),
        HumanMessage(content=f"Analyze this data:\n{data}")
    ])
    return {
        "analysis": response.content,
        "step": "report",
        "messages": [response]
    }

def report_node(state: ResearchState) -> dict:
    """Generate final report."""
    analysis = state.get("analysis", "")
    response = llm.invoke([
        SystemMessage(content="Write a concise research report with key findings and recommendations."),
        HumanMessage(content=f"Based on this analysis:\n{analysis}")
    ])
    return {
        "report": response.content,
        "step": "done",
        "messages": [response]
    }

def build_research_graph():
    """Build a multi-step research pipeline as a graph."""
    graph = StateGraph(ResearchState)

    graph.add_node("research", research_node)
    graph.add_node("analyze", analyze_node)
    graph.add_node("report", report_node)

    graph.set_entry_point("research")
    graph.add_edge("research", "analyze")
    graph.add_edge("analyze", "report")
    graph.add_edge("report", END)

    return graph.compile()

def run_research_pipeline(topic: str):
    """Run the research pipeline."""
    print(f"\nResearch Pipeline: {topic}")
    print("=" * 50)

    research_app = build_research_graph()

    result = research_app.invoke({
        "messages": [HumanMessage(content=f"Research topic: {topic}")],
        "research_topic": topic,
        "research_data": [],
        "analysis": "",
        "report": "",
        "step": "research"
    })

    print(f"\nFinal Report:\n{result['report']}")
    return result


if __name__ == "__main__":
    # Basic agent with tools
    run_agent("Search for information about Python and calculate 2**10")

    # Multi-step research pipeline
    run_research_pipeline("Impact of AI on software development in 2025")
```

## Exercise

### Build a Customer Support Agent with LangGraph

Create a LangGraph agent that handles customer support tickets through a structured workflow:

1. **Graph Structure:**
   ```
   [Classify Ticket] → [Route]
                         ├─ billing → [Billing Agent] → [Draft Response]
                         ├─ technical → [Technical Agent] → [Draft Response]
                         └─ general → [General Agent] → [Draft Response]
   [Draft Response] → [Quality Check]
                       ├─ pass → [Send Response] → END
                       └─ fail → [Revise] → [Quality Check]
   ```

2. **State should include:**
   - messages, ticket_text, category, priority, draft_response, quality_score

3. **Implement:**
   - Classification node that categorizes the ticket
   - Conditional routing based on category
   - Specialized agent nodes for each category
   - Quality check with reflection loop
   - Maximum 2 revision cycles

4. **Test with tickets:**
   - "I was charged twice for my subscription"
   - "My API integration is returning 403 errors"
   - "How do I change my email address?"

<details>
<summary>Hint</summary>
Start with `StateGraph(SupportState)`. Use `add_conditional_edges` for the routing after classification. Each specialized agent is just a different system prompt. For the quality check loop, use a conditional edge that either goes to END (if quality >= 8) or back to a revise node. Count revisions in state to enforce the max of 2.
</details>

## What's Next

LangGraph gives you graph-based agent workflows. Next up is CrewAI, which takes a different approach -- letting you define agents as team members with roles, goals, and collaborative workflows.
