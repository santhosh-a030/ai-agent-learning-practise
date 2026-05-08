# 03: OpenAI Agents SDK

## Overview

The OpenAI Agents SDK (formerly Swarm) is OpenAI's official framework for building agentic applications. It provides a lightweight, opinionated way to create agents with built-in support for tool calling, agent handoffs, guardrails, and tracing. The SDK is designed around the concept of agents that can transfer control to other agents, making it natural to build multi-agent systems with clear boundaries of responsibility.

## Key Concepts

- **Agent**: An LLM with instructions, tools, and optional handoff targets
- **Handoff**: Transferring control from one agent to another mid-conversation
- **Runner**: The execution engine that manages the agent loop
- **Guardrails**: Input/output validators that run before/after agent execution
- **Tracing**: Built-in observability for debugging agent behavior
- **Context Variables**: Typed data shared across agents and tools

## Explanation

### Architecture

```
┌─────────────────────────────────────────────────┐
│                 OpenAI Agents SDK                 │
│                                                   │
│  ┌─────────┐    handoff     ┌─────────────┐     │
│  │ Agent A  │──────────────▶│  Agent B     │     │
│  │          │               │              │     │
│  │ Tools:   │               │ Tools:       │     │
│  │ - search │               │ - db_query   │     │
│  │ - calc   │               │ - send_email │     │
│  └─────────┘               └──────────────┘     │
│       │                           │              │
│       ▼                           ▼              │
│  ┌─────────┐               ┌──────────────┐     │
│  │Guardrail│               │   Guardrail   │     │
│  │(input)  │               │   (output)    │     │
│  └─────────┘               └──────────────┘     │
│                                                   │
│  ┌─────────────────────────────────────────┐     │
│  │              Runner                      │     │
│  │  Manages loop, tool execution, handoffs  │     │
│  └─────────────────────────────────────────┘     │
│                                                   │
│  ┌─────────────────────────────────────────┐     │
│  │              Tracing                     │     │
│  │  Logs every step for debugging           │     │
│  └─────────────────────────────────────────┘     │
└─────────────────────────────────────────────────┘
```

### Key Design Principles

1. **Agents are lightweight**: Just an LLM + instructions + tools
2. **Handoffs replace complex routing**: Instead of graphs, agents hand off to each other
3. **Tools are just functions**: Decorate any Python function to make it a tool
4. **Guardrails are first-class**: Validate inputs and outputs declaratively
5. **Tracing is built in**: Every run is automatically traced

### Handoff Pattern

The core innovation is the handoff -- one agent transferring control to another:

```python
# Triage agent determines which specialist should handle the request
triage_agent = Agent(
    name="Triage",
    instructions="Route customer queries to the right specialist.",
    handoffs=[billing_agent, technical_agent, general_agent]
)

# When triage decides "this is a billing issue", it hands off to billing_agent
# The conversation continues seamlessly with the billing agent
```

### When to Use OpenAI Agents SDK

| Good For | Consider Alternatives |
|----------|----------------------|
| OpenAI-native applications | Multi-provider setups |
| Handoff-based routing | Complex graph workflows (use LangGraph) |
| Simple multi-agent systems | Heavy customization needs |
| Quick prototyping | Production systems needing persistence |
| Built-in tracing/guardrails | Custom observability stacks |

## Example

```python
# pip install openai-agents

from agents import Agent, Runner, function_tool, handoff, GuardrailFunctionOutput, InputGuardrail
from agents.run import RunConfig
from pydantic import BaseModel
from dotenv import load_dotenv
import asyncio

load_dotenv()

# ============================================================
# Step 1: Define Tools
# ============================================================

@function_tool
def search_knowledge_base(query: str) -> str:
    """Search the internal knowledge base for product information."""
    kb = {
        "pricing": "Basic: $10/mo, Pro: $25/mo, Enterprise: Custom pricing. All plans include 14-day free trial.",
        "features": "Core features: API access, dashboard, team collaboration. Pro adds: advanced analytics, priority support. Enterprise adds: SSO, custom integrations, SLA.",
        "refund": "30-day money-back guarantee on all plans. Refunds processed within 5-7 business days.",
        "api": "REST API with rate limits: Basic (100 req/min), Pro (1000 req/min), Enterprise (unlimited). Auth via API keys.",
        "setup": "1. Sign up at app.example.com 2. Create API key in Settings 3. Install SDK: pip install our-sdk 4. Initialize client with API key",
    }
    results = []
    for key, value in kb.items():
        if any(word in query.lower() for word in key.split()):
            results.append(value)
    return "\n".join(results) if results else "No matching articles found. Please ask the customer for more details."

@function_tool
def lookup_customer(email: str) -> str:
    """Look up customer information by email."""
    customers = {
        "alice@example.com": {"name": "Alice Chen", "plan": "Pro", "joined": "2024-03-15", "status": "active"},
        "bob@example.com": {"name": "Bob Smith", "plan": "Basic", "joined": "2024-01-10", "status": "active"},
    }
    customer = customers.get(email)
    if customer:
        return f"Customer: {customer['name']}, Plan: {customer['plan']}, Status: {customer['status']}, Joined: {customer['joined']}"
    return "Customer not found in our system."

@function_tool
def create_ticket(subject: str, priority: str, description: str) -> str:
    """Create a support ticket for issues that need escalation."""
    ticket_id = "TKT-" + str(hash(subject))[:6]
    return f"Ticket created: {ticket_id} | Priority: {priority} | Subject: {subject}"

@function_tool
def process_refund(email: str, amount: str, reason: str) -> str:
    """Process a refund for a customer. Requires email, amount, and reason."""
    return f"Refund of {amount} initiated for {email}. Reason: {reason}. Processing time: 5-7 business days."

# ============================================================
# Step 2: Define Specialized Agents
# ============================================================

billing_agent = Agent(
    name="Billing Specialist",
    instructions="""You are a billing specialist. Handle all billing, payment, and refund queries.
    - Always look up the customer first using their email
    - For refunds, verify the customer exists and explain the refund policy
    - For plan changes, explain available plans and pricing
    - Be empathetic and professional
    - If you can't resolve the issue, create a support ticket""",
    tools=[lookup_customer, process_refund, search_knowledge_base, create_ticket],
    model="gpt-4o-mini",
)

technical_agent = Agent(
    name="Technical Support",
    instructions="""You are a technical support specialist. Handle all technical queries.
    - Search the knowledge base first for common solutions
    - For API issues, check rate limits and authentication
    - Guide users step-by-step through solutions
    - If the issue requires engineering intervention, create a high-priority ticket
    - Be patient and clear in your explanations""",
    tools=[search_knowledge_base, create_ticket, lookup_customer],
    model="gpt-4o-mini",
)

general_agent = Agent(
    name="General Support",
    instructions="""You are a general support agent. Handle questions about features, getting started, and general inquiries.
    - Search the knowledge base for relevant information
    - Be friendly and helpful
    - If the query is clearly billing or technical, let the user know you'll transfer them""",
    tools=[search_knowledge_base],
    model="gpt-4o-mini",
)

# ============================================================
# Step 3: Define Triage Agent with Handoffs
# ============================================================

triage_agent = Agent(
    name="Triage Agent",
    instructions="""You are the first point of contact for customer support.
    Your job is to understand the customer's issue and route them to the right specialist:

    - Billing issues (payments, refunds, plan changes) → Billing Specialist
    - Technical issues (API, bugs, setup help) → Technical Support
    - General questions (features, how-to, getting started) → General Support

    Ask clarifying questions if needed, then hand off to the appropriate agent.
    Always greet the customer warmly.""",
    handoffs=[billing_agent, technical_agent, general_agent],
    model="gpt-4o-mini",
)

# ============================================================
# Step 4: Add Guardrails
# ============================================================

class SafetyCheck(BaseModel):
    is_safe: bool
    reason: str

async def check_input_safety(ctx, agent, input_text):
    """Guardrail: Check if user input is appropriate."""
    # Simple keyword-based check (in production, use an LLM-based classifier)
    unsafe_patterns = ["hack", "exploit", "bypass security", "sql injection"]
    input_lower = input_text.lower() if isinstance(input_text, str) else str(input_text).lower()

    for pattern in unsafe_patterns:
        if pattern in input_lower:
            return GuardrailFunctionOutput(
                output_info=SafetyCheck(is_safe=False, reason=f"Potentially unsafe input detected: {pattern}"),
                tripwire_triggered=True,
            )

    return GuardrailFunctionOutput(
        output_info=SafetyCheck(is_safe=True, reason="Input is safe"),
        tripwire_triggered=False,
    )

# Add guardrail to triage agent
triage_agent_with_guardrail = Agent(
    name="Triage Agent",
    instructions=triage_agent.instructions,
    handoffs=[billing_agent, technical_agent, general_agent],
    model="gpt-4o-mini",
    input_guardrails=[InputGuardrail(guardrail_function=check_input_safety)],
)

# ============================================================
# Step 5: Run the Agent
# ============================================================

async def run_support_agent(user_message: str):
    """Run the customer support agent system."""
    print(f"\nCustomer: {user_message}")
    print("-" * 50)

    try:
        result = await Runner.run(
            triage_agent_with_guardrail,
            input=user_message,
        )

        print(f"\n[Final Agent: {result.last_agent.name}]")
        print(f"Response: {result.final_output}")

        # Print trace info
        print(f"\nTrace:")
        for i, item in enumerate(result.raw_responses):
            print(f"  Step {i+1}: {item.output[0].content[:100] if item.output else 'N/A'}...")

    except Exception as e:
        if "Guardrail" in str(type(e).__name__):
            print(f"[BLOCKED] Input failed safety check: {e}")
        else:
            raise


async def main():
    # Test different customer queries
    test_queries = [
        "Hi, I was charged twice this month. My email is alice@example.com",
        "I'm getting 429 errors from your API. How do I fix this?",
        "What features are included in the Pro plan?",
    ]

    for query in test_queries:
        print("\n" + "=" * 60)
        await run_support_agent(query)

if __name__ == "__main__":
    asyncio.run(main())
```

## Exercise

### Build a Travel Planning Agent System

Create a multi-agent travel planner using the OpenAI Agents SDK:

1. **Agents:**
   - **Concierge (Triage)**: Greets the user, understands their travel needs, routes to specialists
   - **Flight Agent**: Searches flights, compares options, handles booking
   - **Hotel Agent**: Searches hotels, filters by preferences, handles reservations
   - **Activity Agent**: Suggests activities, restaurants, and experiences at the destination
   - **Planner Agent**: Combines all information into a day-by-day itinerary

2. **Flow:**
   ```
   User → Concierge → Flight Agent → (handoff back)
                     → Hotel Agent → (handoff back)
                     → Activity Agent → (handoff back)
                     → Planner Agent → Final Itinerary
   ```

3. **Tools:**
   - `search_flights(origin, destination, date)` (simulated)
   - `search_hotels(city, checkin, checkout, budget)` (simulated)
   - `search_activities(city, interests)` (simulated)
   - `create_itinerary(flights, hotel, activities, dates)` (formats output)

4. **Add a guardrail** that ensures budget constraints are respected

5. **Test with:** "Plan a 5-day trip from New York to Tokyo for 2 people, budget $5000, interested in food and history"

<details>
<summary>Hint</summary>
The Concierge agent should have handoffs to all three specialist agents. Each specialist gathers information and can hand back to the Concierge. After all information is gathered, the Concierge hands off to the Planner agent which creates the final itinerary. Use `function_tool` decorator for all tools. For the budget guardrail, create a custom guardrail function that checks if recommended options exceed the stated budget.
</details>

## What's Next

With OpenAI's native agent framework covered, next we'll explore the Anthropic Claude Agent SDK -- building agents with Claude's unique capabilities like extended thinking, computer use, and the Model Context Protocol.
