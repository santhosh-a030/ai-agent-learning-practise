# Practice Scenarios: AI Agentic Development -- Phase 1 (Foundations)

## Scenario 1: Weather Comparison Agent

**Context:** Your team needs a simple agent that can compare weather conditions across multiple cities for a travel recommendation app.

**Your Task:**
Build a complete agent from scratch (no frameworks) that:
- Accepts a user question like "Should I visit London or Tokyo this week based on weather?"
- Uses the agent loop (Perceive -> Think -> Act -> Observe -> Repeat/Finish)
- Calls a `get_weather(city)` tool to fetch weather data
- Compares results and provides a recommendation

**Requirements:**
- Implement the full agent loop with a `max_steps` limit of 5
- Define the `get_weather` tool using OpenAI's function calling JSON schema format
- Handle the case where the tool returns an error
- Print each step (thought, action, observation) for debugging
- Use `temperature=0` for deterministic behavior

**Hint:** The LLM should call `get_weather` for each city, then compare results in a final response.

---

## Solution

```python
import openai
import json
from dotenv import load_dotenv

load_dotenv()
client = openai.OpenAI()

# Simulated weather tool
def get_weather(city: str) -> str:
    data = {
        "London": '{"temp": "12C", "condition": "Rainy", "humidity": "85%"}',
        "Tokyo": '{"temp": "24C", "condition": "Sunny", "humidity": "45%"}',
        "Paris": '{"temp": "15C", "condition": "Cloudy", "humidity": "70%"}',
    }
    return data.get(city, json.dumps({"error": f"No weather data for {city}"}))

tools = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get current weather conditions for a city. Returns temp, condition, and humidity.",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name (e.g., London, Tokyo)"}
                },
                "required": ["city"]
            }
        }
    }
]

tool_map = {"get_weather": get_weather}

def run_weather_agent(question: str, max_steps: int = 5):
    messages = [
        {"role": "system", "content": "You are a travel weather advisor. Compare weather across cities and recommend the best destination. Use the get_weather tool for each city mentioned."},
        {"role": "user", "content": question}
    ]

    for step in range(max_steps):
        print(f"\n--- Step {step + 1} ---")

        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages,
            tools=tools,
            temperature=0,
        )

        message = response.choices[0].message
        messages.append(message)

        if not message.tool_calls:
            print(f"[FINAL] {message.content}")
            return message.content

        for tc in message.tool_calls:
            func_name = tc.function.name
            func_args = json.loads(tc.function.arguments)
            print(f"[ACTION] {func_name}({func_args})")

            try:
                result = tool_map[func_name](**func_args)
            except Exception as e:
                result = json.dumps({"error": str(e)})

            print(f"[OBSERVE] {result}")
            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": result
            })

    return "Max steps reached."

if __name__ == "__main__":
    run_weather_agent("Should I visit London or Tokyo this week based on weather?")
```

---

## Scenario 2: Ticket Classifier with Structured Output

**Context:** A customer support team needs an automated system that classifies incoming support tickets into categories and priorities, producing consistent JSON output every time.

**Your Task:**
Build a classifier that:
- Takes a support ticket as input text
- Uses a well-designed system prompt with role, rules, and output format
- Returns a Pydantic-validated structured response with: `category`, `priority`, `confidence`, `summary`
- Uses `temperature=0` for consistent classification

**Requirements:**
- Design a system prompt using all 6 components (role, tools, rules, format, constraints, completion criteria)
- Use OpenAI's `beta.chat.completions.parse()` with a Pydantic model
- Handle at least 4 categories: `billing`, `technical`, `account`, `general`
- Handle 4 priorities: `low`, `medium`, `high`, `urgent`
- Classify these 3 test tickets and print results

**Test tickets:**
1. "I can't log in and my presentation is in 20 minutes!"
2. "Just wondering about your refund policy"
3. "Your API keeps returning 500 errors on the /users endpoint"

---

## Solution

```python
import openai
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv()
client = openai.OpenAI()

class TicketClassification(BaseModel):
    category: str
    priority: str
    confidence: float
    summary: str

SYSTEM_PROMPT = """You are an expert customer support ticket classifier.

## Role
Senior support operations analyst with 10 years experience.

## Rules
- Classify every ticket into exactly one category and one priority
- Base priority on urgency indicators (time pressure, business impact, severity)
- Confidence should reflect how certain you are (0.0 to 1.0)
- Summary should be one sentence capturing the core issue

## Categories
- billing: Payment, charges, refunds, invoicing, subscription changes
- technical: Bugs, errors, API issues, integration problems, performance
- account: Login issues, password reset, profile changes, access problems
- general: Feature questions, how-to, feedback, general inquiries

## Priorities
- urgent: Blocking issue, immediate business impact, time-critical
- high: Significant issue, affects workflow, needs quick resolution
- medium: Moderate issue, has workaround, standard response time
- low: Minor issue, informational, no immediate impact

## Constraints
- Never classify a ticket into multiple categories
- Always provide confidence between 0.0 and 1.0"""

def classify_ticket(ticket_text: str) -> TicketClassification:
    response = client.beta.chat.completions.parse(
        model="gpt-4o-mini",
        temperature=0,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Classify this support ticket:\n\n{ticket_text}"}
        ],
        response_format=TicketClassification,
    )
    return response.choices[0].message.parsed

if __name__ == "__main__":
    tickets = [
        "I can't log in and my presentation is in 20 minutes!",
        "Just wondering about your refund policy",
        "Your API keeps returning 500 errors on the /users endpoint",
    ]

    for ticket in tickets:
        result = classify_ticket(ticket)
        print(f"\nTicket: {ticket}")
        print(f"  Category:   {result.category}")
        print(f"  Priority:   {result.priority}")
        print(f"  Confidence: {result.confidence}")
        print(f"  Summary:    {result.summary}")
```

---

## Scenario 3: Conversation Memory Manager

**Context:** You're building an assistant that remembers key facts about users across a long conversation. The conversation can be very long, so you need to manage context window limits.

**Your Task:**
Build a `ConversationManager` class that:
- Stores messages in a list (short-term memory)
- Automatically summarizes old messages when the count exceeds a threshold
- Extracts and stores key facts (name, preferences, etc.) in a separate dictionary (working memory)
- Injects relevant facts into the system prompt at each turn

**Requirements:**
- Set `max_messages=8` before triggering summarization
- Use the LLM to generate the summary (not just truncation)
- Maintain a `facts` dictionary that persists even after summarization
- Test with a 12-message conversation where the user shares their name, job, and preferences
- After summarization, verify the agent still knows the user's name

---

## Solution

```python
import openai
import json
from dotenv import load_dotenv

load_dotenv()
client = openai.OpenAI()

class ConversationManager:
    def __init__(self, max_messages: int = 8):
        self.max_messages = max_messages
        self.messages = []
        self.summary = ""
        self.facts = {}  # Working memory

    def _build_system_prompt(self) -> str:
        base = "You are a helpful personal assistant. Remember details the user shares."
        if self.facts:
            facts_text = "\n".join(f"- {k}: {v}" for k, v in self.facts.items())
            base += f"\n\nKnown facts about the user:\n{facts_text}"
        if self.summary:
            base += f"\n\nPrevious conversation summary:\n{self.summary}"
        return base

    def _extract_facts(self, user_msg: str, assistant_msg: str):
        """Use LLM to extract key facts from the exchange."""
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            temperature=0,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": 'Extract key facts about the user from this exchange. Return JSON: {"facts": {"key": "value"}} or {"facts": {}} if no new facts.'},
                {"role": "user", "content": f"User said: {user_msg}\nAssistant said: {assistant_msg}"}
            ]
        )
        new_facts = json.loads(response.choices[0].message.content).get("facts", {})
        self.facts.update(new_facts)

    def _summarize_old_messages(self):
        """Summarize the oldest half of messages."""
        non_system = [m for m in self.messages if m["role"] != "system"]
        half = len(non_system) // 2
        to_summarize = non_system[:half]
        to_keep = non_system[half:]

        response = client.chat.completions.create(
            model="gpt-4o-mini",
            temperature=0,
            messages=[
                {"role": "user", "content": f"Summarize this conversation concisely:\n\nPrevious summary: {self.summary or 'None'}\n\nMessages:\n{json.dumps(to_summarize, indent=2)}"}
            ]
        )
        self.summary = response.choices[0].message.content
        self.messages = to_keep
        print(f"[MEMORY] Summarized {len(to_summarize)} messages, keeping {len(to_keep)}")

    def chat(self, user_input: str) -> str:
        self.messages.append({"role": "user", "content": user_input})

        # Check if we need to summarize
        if len(self.messages) > self.max_messages:
            self._summarize_old_messages()

        # Build full message list with system prompt
        full_messages = [
            {"role": "system", "content": self._build_system_prompt()},
            *self.messages
        ]

        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=full_messages,
            temperature=0.3,
        )
        assistant_msg = response.choices[0].message.content
        self.messages.append({"role": "assistant", "content": assistant_msg})

        # Extract facts
        self._extract_facts(user_input, assistant_msg)

        return assistant_msg


if __name__ == "__main__":
    mgr = ConversationManager(max_messages=8)

    exchanges = [
        "Hi! My name is Santhosh.",
        "I work as a backend engineer at a fintech startup.",
        "I prefer Python over JavaScript for most tasks.",
        "I'm currently learning about AI agents.",
        "My favorite framework so far is FastAPI.",
        "What do you think about LangGraph?",
        "Can you recommend some resources for learning agents?",
        "By the way, I use VS Code as my editor.",
        "I usually work in the mornings, from 8am to noon.",
        "What was my name again? Do you remember my job?",
    ]

    for msg in exchanges:
        print(f"\nUser: {msg}")
        response = mgr.chat(msg)
        print(f"Assistant: {response}")

    print(f"\n--- Extracted Facts ---")
    for k, v in mgr.facts.items():
        print(f"  {k}: {v}")
```

---

## Scenario 4: Multi-Tool Shopping Assistant

**Context:** An e-commerce company wants a basic shopping assistant agent that can search products, check inventory, and calculate order totals.

**Your Task:**
Build an agent with 3 tools that handles a complex customer query requiring multiple tool calls in sequence.

**Requirements:**
- Tools: `search_products(query)`, `check_stock(product_name)`, `calculate_total(items: list)`
- Define all tools with proper JSON Schema including descriptions
- Support parallel tool calls (the LLM may call `check_stock` for multiple items at once)
- Handle tool errors gracefully (feed error back to LLM so it can adapt)
- Test with: "I want a wireless mouse and a mechanical keyboard. Are they in stock? What's the total?"
- Print the full trace of tool calls

---

## Solution

```python
import openai
import json
from dotenv import load_dotenv

load_dotenv()
client = openai.OpenAI()

# Simulated product database
PRODUCTS = {
    "Wireless Mouse": {"price": 29.99, "stock": 45},
    "Mechanical Keyboard": {"price": 89.99, "stock": 12},
    "USB-C Hub": {"price": 49.99, "stock": 0},
    "Monitor Stand": {"price": 39.99, "stock": 30},
}

def search_products(query: str) -> str:
    matches = [
        {"name": name, "price": info["price"]}
        for name, info in PRODUCTS.items()
        if any(w.lower() in name.lower() for w in query.split())
    ]
    return json.dumps({"results": matches}) if matches else json.dumps({"results": [], "message": "No products found"})

def check_stock(product_name: str) -> str:
    for name, info in PRODUCTS.items():
        if product_name.lower() in name.lower():
            return json.dumps({"product": name, "in_stock": info["stock"] > 0, "quantity": info["stock"]})
    return json.dumps({"error": f"Product '{product_name}' not found"})

def calculate_total(items: list) -> str:
    total = 0
    breakdown = []
    for item in items:
        for name, info in PRODUCTS.items():
            if item["name"].lower() in name.lower():
                qty = item.get("quantity", 1)
                subtotal = info["price"] * qty
                total += subtotal
                breakdown.append({"product": name, "price": info["price"], "qty": qty, "subtotal": subtotal})
    return json.dumps({"breakdown": breakdown, "total": round(total, 2)})

tools = [
    {"type": "function", "function": {
        "name": "search_products",
        "description": "Search the product catalog. Use when the user asks about available products.",
        "parameters": {"type": "object", "properties": {"query": {"type": "string", "description": "Search terms"}}, "required": ["query"]}
    }},
    {"type": "function", "function": {
        "name": "check_stock",
        "description": "Check if a specific product is in stock. Use for availability queries.",
        "parameters": {"type": "object", "properties": {"product_name": {"type": "string"}}, "required": ["product_name"]}
    }},
    {"type": "function", "function": {
        "name": "calculate_total",
        "description": "Calculate total price for a list of items. Each item needs 'name' and optional 'quantity'.",
        "parameters": {"type": "object", "properties": {
            "items": {"type": "array", "items": {"type": "object", "properties": {"name": {"type": "string"}, "quantity": {"type": "integer", "default": 1}}, "required": ["name"]}}
        }, "required": ["items"]}
    }},
]

tool_map = {"search_products": search_products, "check_stock": check_stock, "calculate_total": lambda items: calculate_total(items)}

def run_agent(question: str, max_steps: int = 6):
    messages = [
        {"role": "system", "content": "You are a shopping assistant. Help customers find products, check stock, and calculate totals. Use tools for accurate information."},
        {"role": "user", "content": question}
    ]
    print(f"Customer: {question}\n")

    for step in range(max_steps):
        response = client.chat.completions.create(model="gpt-4o-mini", messages=messages, tools=tools, temperature=0)
        msg = response.choices[0].message
        messages.append(msg)

        if not msg.tool_calls:
            print(f"\nAssistant: {msg.content}")
            return msg.content

        for tc in msg.tool_calls:
            name = tc.function.name
            args = json.loads(tc.function.arguments)
            print(f"  [TOOL] {name}({json.dumps(args)})")
            try:
                if name == "calculate_total":
                    result = calculate_total(args["items"])
                else:
                    result = tool_map[name](**args)
            except Exception as e:
                result = json.dumps({"error": str(e)})
            print(f"  [RESULT] {result}")
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": result})

if __name__ == "__main__":
    run_agent("I want a wireless mouse and a mechanical keyboard. Are they in stock? What's the total?")
```
