# Practice Scenarios: AI Agentic Development -- Phase 3 (Frameworks)

## Scenario 1: LangGraph Order Processing Pipeline

**Context:** An e-commerce company needs a structured order processing workflow that classifies orders, validates payment, checks inventory, and sends notifications.

**Your Task:**
Build a LangGraph `StateGraph` with this flow:
```
[Classify Order] → [Validate Payment] → [Check Inventory]
                                          ├─ In stock → [Confirm Order] → END
                                          └─ Out of stock → [Notify Backorder] → END
```

**Requirements:**
- Define a `OrderState(TypedDict)` with: `messages`, `order_type`, `payment_valid`, `in_stock`, `status`
- Each node is a function that updates state
- Use `add_conditional_edges` for the inventory check branching
- Use `ChatOpenAI` with tool binding for the classification node
- Print the state at each node for debugging

---

## Solution

```python
from typing import TypedDict, Annotated, Literal
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage
from dotenv import load_dotenv

load_dotenv()

class OrderState(TypedDict):
    messages: Annotated[list, add_messages]
    order_type: str
    payment_valid: bool
    in_stock: bool
    status: str

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

def classify_order(state: OrderState) -> dict:
    response = llm.invoke([
        HumanMessage(content=f"Classify this order as 'standard' or 'express'. Just return the word.\n\nOrder: {state['messages'][-1].content}")
    ])
    order_type = "express" if "express" in response.content.lower() else "standard"
    print(f"  [Classify] Type: {order_type}")
    return {"order_type": order_type, "status": "classified"}

def validate_payment(state: OrderState) -> dict:
    # Simulate payment validation
    valid = True  # Would call payment API in production
    print(f"  [Payment] Valid: {valid}")
    return {"payment_valid": valid, "status": "payment_checked"}

def check_inventory(state: OrderState) -> dict:
    # Simulate inventory check
    in_stock = "headphones" not in state["messages"][-1].content.lower()
    print(f"  [Inventory] In stock: {in_stock}")
    return {"in_stock": in_stock, "status": "inventory_checked"}

def confirm_order(state: OrderState) -> dict:
    print(f"  [Confirm] Order confirmed! ({state['order_type']})")
    return {"status": "confirmed", "messages": [HumanMessage(content="Order confirmed!")]}

def notify_backorder(state: OrderState) -> dict:
    print(f"  [Backorder] Customer notified of backorder")
    return {"status": "backordered", "messages": [HumanMessage(content="Item backordered, we'll notify you.")]}

def route_inventory(state: OrderState) -> Literal["confirm", "backorder"]:
    return "confirm" if state["in_stock"] else "backorder"

# Build graph
workflow = StateGraph(OrderState)
workflow.add_node("classify", classify_order)
workflow.add_node("payment", validate_payment)
workflow.add_node("inventory", check_inventory)
workflow.add_node("confirm", confirm_order)
workflow.add_node("backorder", notify_backorder)

workflow.set_entry_point("classify")
workflow.add_edge("classify", "payment")
workflow.add_edge("payment", "inventory")
workflow.add_conditional_edges("inventory", route_inventory, {"confirm": "confirm", "backorder": "backorder"})
workflow.add_edge("confirm", END)
workflow.add_edge("backorder", END)

app = workflow.compile()

# Test
result = app.invoke({
    "messages": [HumanMessage(content="I'd like to order express delivery wireless mouse")],
    "order_type": "", "payment_valid": False, "in_stock": False, "status": "new"
})
print(f"\nFinal status: {result['status']}")
```

---

## Scenario 2: CrewAI Content Team

**Context:** A marketing team needs a crew that creates a product announcement: researcher finds market context, writer drafts the announcement, editor polishes it.

**Your Task:**
Build a 3-agent CrewAI crew with sequential process.

**Requirements:**
- Researcher: finds market context and competitor info
- Writer: creates the announcement using research
- Editor: reviews and polishes for quality
- Each task uses `context` to chain outputs
- Test with: "Announce the launch of an AI-powered grammar checker for developers"

---

## Solution

```python
from crewai import Agent, Task, Crew, Process
from crewai.tools import tool
from dotenv import load_dotenv

load_dotenv()

@tool("Market Research Tool")
def research_tool(query: str) -> str:
    """Search for market and competitor information."""
    data = {
        "grammar checker market": "Grammar checker market valued at $1.2B (2024). Key players: Grammarly, ProWritingAid. Developer-focused tools are underserved.",
        "developer writing tools": "Developers write 20-30% of their time (docs, PRs, emails). Most tools aren't optimized for technical content.",
    }
    for k, v in data.items():
        if any(w in query.lower() for w in k.split()):
            return v
    return "General: AI writing assistants growing 25% YoY."

researcher = Agent(
    role="Market Research Analyst",
    goal="Find market context and competitive landscape for product announcements",
    backstory="15 years in tech market research. Known for actionable insights.",
    tools=[research_tool], verbose=True, allow_delegation=False,
)

writer = Agent(
    role="Product Announcement Writer",
    goal="Create compelling, clear product announcements that generate excitement",
    backstory="Senior copywriter specializing in developer tools. Balances technical accuracy with excitement.",
    verbose=True, allow_delegation=False,
)

editor = Agent(
    role="Senior Editor",
    goal="Ensure announcements are polished, accurate, and impactful",
    backstory="10 years editing tech publications. Meticulous about clarity and tone.",
    verbose=True, allow_delegation=False,
)

research_task = Task(
    description="Research the market context for an AI-powered grammar checker for developers. Find market size, competitors, and why this matters for developers.",
    expected_output="Market research brief with statistics and competitive context",
    agent=researcher,
)

writing_task = Task(
    description="Write a product launch announcement (300-400 words) based on the research. Include: headline, key benefits for developers, market positioning, call to action.",
    expected_output="Complete product announcement in markdown",
    agent=writer, context=[research_task],
)

editing_task = Task(
    description="Review and polish the announcement. Check for: clarity, technical accuracy, excitement level, grammar. Return the final version.",
    expected_output="Final polished announcement ready for publication",
    agent=editor, context=[writing_task],
)

crew = Crew(
    agents=[researcher, writer, editor],
    tasks=[research_task, writing_task, editing_task],
    process=Process.sequential, verbose=True,
)

result = crew.kickoff()
print(f"\n{'='*60}\nFINAL ANNOUNCEMENT:\n{'='*60}\n{result}")
```

---

## Scenario 3: OpenAI Agents SDK Customer Router

**Context:** Build a customer support system where a triage agent routes queries to specialist agents using handoffs.

**Your Task:**
Create a 4-agent system using the OpenAI Agents SDK:
- Triage agent (routes to specialists)
- Billing specialist (handles payment queries)
- Technical specialist (handles API/bug issues)
- Account specialist (handles login/profile issues)

**Requirements:**
- Triage agent has handoffs to all 3 specialists
- Each specialist has relevant tools
- Add an input guardrail for content safety
- Test with 3 different types of queries

---

## Solution

```python
from agents import Agent, Runner, function_tool, GuardrailFunctionOutput, InputGuardrail
from pydantic import BaseModel
import asyncio
from dotenv import load_dotenv

load_dotenv()

@function_tool
def lookup_account(email: str) -> str:
    """Look up customer account details by email."""
    accounts = {"test@example.com": "Plan: Pro, Status: Active, Balance: $0"}
    return accounts.get(email, "Account not found")

@function_tool
def check_api_status(endpoint: str) -> str:
    """Check the status of an API endpoint."""
    return f"Endpoint {endpoint}: Status 200 OK, Avg latency: 150ms"

@function_tool
def process_refund(email: str, amount: str) -> str:
    """Process a refund for a customer."""
    return f"Refund of {amount} queued for {email}. Processing in 5-7 days."

billing = Agent(name="Billing", instructions="Handle billing queries. Look up accounts and process refunds when needed.",
    tools=[lookup_account, process_refund], model="gpt-4o-mini")

technical = Agent(name="Technical", instructions="Handle technical issues. Check API status and troubleshoot.",
    tools=[check_api_status, lookup_account], model="gpt-4o-mini")

account = Agent(name="Account", instructions="Handle account issues like login and profile changes.",
    tools=[lookup_account], model="gpt-4o-mini")

class Safety(BaseModel):
    is_safe: bool
    reason: str

async def safety_check(ctx, agent, input_text):
    blocked = ["hack", "exploit", "injection"]
    text = str(input_text).lower()
    for word in blocked:
        if word in text:
            return GuardrailFunctionOutput(
                output_info=Safety(is_safe=False, reason=f"Blocked: {word}"),
                tripwire_triggered=True)
    return GuardrailFunctionOutput(output_info=Safety(is_safe=True, reason="OK"), tripwire_triggered=False)

triage = Agent(
    name="Triage",
    instructions="Route customers: billing issues -> Billing, technical/API -> Technical, account/login -> Account.",
    handoffs=[billing, technical, account],
    model="gpt-4o-mini",
    input_guardrails=[InputGuardrail(guardrail_function=safety_check)],
)

async def test():
    queries = [
        "I was double charged this month. My email is test@example.com",
        "The /api/users endpoint is returning 500 errors",
        "I forgot my password and can't log in",
    ]
    for q in queries:
        print(f"\n{'='*50}\nCustomer: {q}")
        result = await Runner.run(triage, input=q)
        print(f"Handled by: {result.last_agent.name}")
        print(f"Response: {result.final_output[:200]}")

asyncio.run(test())
```

---

## Scenario 4: Claude Agent with Extended Thinking

**Context:** Build a code analysis agent using the Anthropic SDK that uses extended thinking for deep reasoning before making tool calls.

**Your Task:**
Create a Claude agent that analyzes Python code for security vulnerabilities using extended thinking + tool use.

**Requirements:**
- Tool: `check_vulnerability(code_pattern: str)` -- checks if a pattern is vulnerable
- Enable extended thinking with 8000 token budget
- Print thinking blocks to see Claude's reasoning
- Test with code containing SQL injection and eval() usage

---

## Solution

```python
import anthropic
import json
from dotenv import load_dotenv

load_dotenv()
client = anthropic.Anthropic()

VULN_DB = {
    "eval(": "CRITICAL: eval() executes arbitrary code. Use ast.literal_eval() for safe parsing.",
    "exec(": "CRITICAL: exec() executes arbitrary code. Avoid or sandbox heavily.",
    "f-string sql": "CRITICAL: SQL injection via f-strings. Use parameterized queries.",
    "pickle.loads": "HIGH: Pickle deserialization can execute arbitrary code. Use JSON instead.",
    "os.system": "HIGH: Command injection risk. Use subprocess with shell=False.",
}

tools = [{"name": "check_vulnerability", "description": "Check if a code pattern has known vulnerabilities",
    "input_schema": {"type": "object", "properties": {"code_pattern": {"type": "string"}}, "required": ["code_pattern"]}}]

def check_vulnerability(code_pattern: str) -> str:
    for pattern, desc in VULN_DB.items():
        if pattern.lower() in code_pattern.lower():
            return desc
    return "No known vulnerability for this pattern."

SAMPLE_CODE = '''
def get_user(user_id):
    query = f"SELECT * FROM users WHERE id = {user_id}"
    result = db.execute(query)
    config = eval(request.args.get("config", "{}"))
    return result
'''

messages = [{"role": "user", "content": f"Analyze this code for security vulnerabilities:\n```python\n{SAMPLE_CODE}\n```"}]

for step in range(5):
    response = client.messages.create(
        model="claude-sonnet-4-6-20250514", max_tokens=8000,
        thinking={"type": "enabled", "budget_tokens": 5000},
        system="You are a security analyst. Use check_vulnerability for each suspicious pattern. Be thorough.",
        tools=tools, messages=messages,
    )

    messages.append({"role": "assistant", "content": response.content})
    tool_blocks = []

    for block in response.content:
        if block.type == "thinking":
            print(f"\n[Thinking] {block.thinking[:200]}...")
        elif block.type == "text":
            print(f"\n[Analysis] {block.text}")
        elif block.type == "tool_use":
            tool_blocks.append(block)
            print(f"\n[Check] {block.input}")

    if not tool_blocks:
        break

    tool_results = []
    for block in tool_blocks:
        result = check_vulnerability(block.input["code_pattern"])
        print(f"  -> {result}")
        tool_results.append({"type": "tool_result", "tool_use_id": block.id, "content": result})
    messages.append({"role": "user", "content": tool_results})
```
