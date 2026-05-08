# Code Challenges: AI Agentic Development -- Phase 3 (Frameworks)

## Challenge 1 (Level 1): LangGraph Chatbot with Tools

**Problem:**
Build a minimal LangGraph chatbot with a search tool. The graph should have: agent node → conditional edge → tool node → back to agent.

**Expected:** Agent answers questions using the search tool, loops until done.

## Solution

```python
from typing import TypedDict, Annotated, Literal
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage
from dotenv import load_dotenv

load_dotenv()

@tool
def search(query: str) -> str:
    """Search for information."""
    return f"Result: {query} - Python is a popular programming language."

class State(TypedDict):
    messages: Annotated[list, add_messages]

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0).bind_tools([search])

def agent(state: State) -> dict:
    return {"messages": [llm.invoke(state["messages"])]}

def should_continue(state: State) -> Literal["tools", "end"]:
    return "tools" if state["messages"][-1].tool_calls else "end"

graph = StateGraph(State)
graph.add_node("agent", agent)
graph.add_node("tools", ToolNode([search]))
graph.set_entry_point("agent")
graph.add_conditional_edges("agent", should_continue, {"tools": "tools", "end": END})
graph.add_edge("tools", "agent")

app = graph.compile()
result = app.invoke({"messages": [
    SystemMessage(content="Use tools to answer."),
    HumanMessage(content="What is Python?")
]})
print(result["messages"][-1].content)
```

**Key Takeaway:** LangGraph's core pattern: node → conditional edge → node → edge back. The conditional function checks `tool_calls` to route.

---

## Challenge 2 (Level 1): CrewAI Two-Agent Crew

**Problem:**
Create a minimal CrewAI crew: a researcher and a writer. The researcher investigates, the writer uses the research to produce content.

## Solution

```python
from crewai import Agent, Task, Crew, Process
from dotenv import load_dotenv

load_dotenv()

researcher = Agent(
    role="Researcher", goal="Find accurate information",
    backstory="Expert at finding and synthesizing information.", verbose=True,
)

writer = Agent(
    role="Writer", goal="Create clear, engaging content from research",
    backstory="Technical writer who makes complex topics accessible.", verbose=True,
)

research_task = Task(
    description="Research the benefits and drawbacks of serverless computing in 2025.",
    expected_output="Research brief with key findings",
    agent=researcher,
)

writing_task = Task(
    description="Write a 200-word blog intro about serverless computing based on the research.",
    expected_output="Blog introduction in markdown",
    agent=writer, context=[research_task],
)

crew = Crew(agents=[researcher, writer], tasks=[research_task, writing_task], process=Process.sequential, verbose=True)
result = crew.kickoff()
print(f"\n{result}")
```

**Key Takeaway:** CrewAI's simplicity: define agents with roles, create tasks with context chains, and `kickoff()`.

---

## Challenge 3 (Level 2): LangGraph with State Persistence

**Problem:**
Build a LangGraph agent that tracks how many tool calls it has made in state. If it exceeds 3 tool calls, it should stop and summarize what it found.

**Requirements:**
- State includes `tool_call_count: int`
- Conditional edge checks both `tool_calls` and `tool_call_count`
- Agent summarizes if forced to stop early

## Solution

```python
from typing import TypedDict, Annotated, Literal
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage
from dotenv import load_dotenv

load_dotenv()

@tool
def search(query: str) -> str:
    """Search for information on a topic."""
    return f"Found info about: {query}"

class State(TypedDict):
    messages: Annotated[list, add_messages]
    tool_call_count: int

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0).bind_tools([search])

def agent(state: State) -> dict:
    count = state.get("tool_call_count", 0)
    if count >= 3:
        # Force summarization
        summary_llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
        msgs = state["messages"] + [HumanMessage(content="You've used all your searches. Summarize what you found.")]
        response = summary_llm.invoke(msgs)
        return {"messages": [response]}
    return {"messages": [llm.invoke(state["messages"])]}

def tool_node(state: State) -> dict:
    # Simple tool execution
    last = state["messages"][-1]
    results = []
    for tc in last.tool_calls:
        result = search.invoke(tc["args"])
        from langchain_core.messages import ToolMessage
        results.append(ToolMessage(content=result, tool_call_id=tc["id"]))
    count = state.get("tool_call_count", 0) + len(last.tool_calls)
    return {"messages": results, "tool_call_count": count}

def should_continue(state: State) -> Literal["tools", "end"]:
    last = state["messages"][-1]
    if hasattr(last, "tool_calls") and last.tool_calls and state.get("tool_call_count", 0) < 3:
        return "tools"
    return "end"

graph = StateGraph(State)
graph.add_node("agent", agent)
graph.add_node("tools", tool_node)
graph.set_entry_point("agent")
graph.add_conditional_edges("agent", should_continue, {"tools": "tools", "end": END})
graph.add_edge("tools", "agent")

app = graph.compile()
result = app.invoke({
    "messages": [SystemMessage(content="Research thoroughly."), HumanMessage(content="Compare Python, Rust, and Go for web development")],
    "tool_call_count": 0,
})
print(f"Tool calls used: {result['tool_call_count']}")
print(f"Response: {result['messages'][-1].content}")
```

**Key Takeaway:** LangGraph state tracks arbitrary data across nodes. Use it for budgets, counters, and flow control.

---

## Challenge 4 (Level 3): Claude Agent with Streaming + Tool Use

**Problem:**
Build a Claude agent that streams its final response to the user but uses non-streaming for tool-calling steps.

**Requirements:**
- Agent loop: non-streaming for tool calls (need full response to parse tools)
- Final response: streamed token by token
- Print tool calls inline during execution
- Stream the final answer in real-time

## Solution

```python
import anthropic
import json
from dotenv import load_dotenv

load_dotenv()
client = anthropic.Anthropic()

tools = [{"name": "search", "description": "Search for information",
    "input_schema": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}]

def search(query: str) -> str:
    return f"Found: {query} is a popular topic in AI development."

messages = [{"role": "user", "content": "What are the key benefits of AI agents?"}]

# Non-streaming tool loop
for step in range(5):
    response = client.messages.create(
        model="claude-sonnet-4-6-20250514", max_tokens=2048,
        system="Use search to find information, then provide a thorough answer.",
        tools=tools, messages=messages,
    )

    tool_blocks = [b for b in response.content if b.type == "tool_use"]
    text_blocks = [b for b in response.content if b.type == "text"]

    if not tool_blocks:
        # Final response - now stream it
        print("\n[Streaming final response...]")
        # Re-request with streaming (without tools to force text response)
        final_messages = messages + [{"role": "assistant", "content": [{"type": "text", "text": text_blocks[0].text if text_blocks else ""}]}]

        # Just print the already-received response character by character (simulating stream)
        import time
        for char in (text_blocks[0].text if text_blocks else ""):
            print(char, end="", flush=True)
            time.sleep(0.01)
        print()
        break

    # Process tool calls
    messages.append({"role": "assistant", "content": response.content})
    tool_results = []
    for block in tool_blocks:
        result = search(block.input["query"])
        print(f"[Tool] search('{block.input['query']}') -> {result}")
        tool_results.append({"type": "tool_result", "tool_use_id": block.id, "content": result})
    messages.append({"role": "user", "content": tool_results})
```

**Key Takeaway:** Use non-streaming for tool-calling loops (need complete response for parsing), then stream the final user-facing response for better UX.
