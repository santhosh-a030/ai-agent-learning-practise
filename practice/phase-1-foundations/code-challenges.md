# Code Challenges: AI Agentic Development -- Phase 1 (Foundations)

## Challenge 1 (Level 1): Basic Agent Loop

**Problem:**
Implement a minimal agent loop that uses a single `calculate(expression)` tool. The agent should accept a math word problem, call the calculator as needed, and return the final answer.

**Starter Code:**
```python
import openai
import json
from dotenv import load_dotenv

load_dotenv()
client = openai.OpenAI()

def calculate(expression: str) -> str:
    """Evaluate a math expression."""
    try:
        return str(eval(expression))
    except Exception as e:
        return f"Error: {e}"

# TODO: Define the tool schema
tools = [...]

# TODO: Implement the agent loop
def run_agent(question: str) -> str:
    pass

# Test
run_agent("If a shirt costs $25 and I buy 3, with a 10% discount, how much do I pay?")
```

**Expected Output/Behavior:**
The agent should call `calculate("25 * 3")` then `calculate("75 * 0.9")` (or similar), then respond: "You would pay $67.50."

## Solution

```python
import openai
import json
from dotenv import load_dotenv

load_dotenv()
client = openai.OpenAI()

def calculate(expression: str) -> str:
    try:
        return str(eval(expression))
    except Exception as e:
        return f"Error: {e}"

tools = [
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Evaluate a mathematical expression. Use for any calculations.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "Math expression (e.g., '25 * 3 * 0.9')"}
                },
                "required": ["expression"]
            }
        }
    }
]

def run_agent(question: str) -> str:
    messages = [
        {"role": "system", "content": "You are a math assistant. Use the calculate tool for all arithmetic. Show your work."},
        {"role": "user", "content": question}
    ]

    for step in range(5):
        response = client.chat.completions.create(
            model="gpt-4o-mini", messages=messages, tools=tools, temperature=0
        )
        msg = response.choices[0].message
        messages.append(msg)

        if not msg.tool_calls:
            print(f"Answer: {msg.content}")
            return msg.content

        for tc in msg.tool_calls:
            args = json.loads(tc.function.arguments)
            result = calculate(args["expression"])
            print(f"  calc({args['expression']}) = {result}")
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": result})

    return "Max steps"

run_agent("If a shirt costs $25 and I buy 3, with a 10% discount, how much do I pay?")
```

**Key Takeaway:** The core agent loop is just: call LLM -> check for tool calls -> execute tools -> feed results back -> repeat.

---

## Challenge 2 (Level 1): Structured Output Parser

**Problem:**
Create a function that takes a product review and returns a structured analysis using Pydantic models. Use `response_format` to ensure the output is always valid.

**Starter Code:**
```python
from pydantic import BaseModel

class ReviewAnalysis(BaseModel):
    sentiment: str        # "positive", "negative", "neutral"
    rating: int           # 1-5
    key_points: list[str] # Main points from the review
    recommended: bool

# TODO: Implement
def analyze_review(review_text: str) -> ReviewAnalysis:
    pass

# Test
result = analyze_review("This laptop is incredible! The battery lasts 12 hours and the keyboard feels amazing. Only downside is the webcam quality is poor. Overall highly recommend for developers.")
print(result)
```

**Expected:** A valid `ReviewAnalysis` object with sentiment="positive", rating=4 or 5, etc.

## Solution

```python
import openai
from pydantic import BaseModel
from dotenv import load_dotenv

load_dotenv()
client = openai.OpenAI()

class ReviewAnalysis(BaseModel):
    sentiment: str
    rating: int
    key_points: list[str]
    recommended: bool

def analyze_review(review_text: str) -> ReviewAnalysis:
    response = client.beta.chat.completions.parse(
        model="gpt-4o-mini",
        temperature=0,
        messages=[
            {"role": "system", "content": "Analyze product reviews. Extract sentiment (positive/negative/neutral), rating (1-5), key points, and recommendation."},
            {"role": "user", "content": f"Analyze this review:\n\n{review_text}"}
        ],
        response_format=ReviewAnalysis,
    )
    return response.choices[0].message.parsed

result = analyze_review(
    "This laptop is incredible! The battery lasts 12 hours and the keyboard feels amazing. "
    "Only downside is the webcam quality is poor. Overall highly recommend for developers."
)
print(f"Sentiment: {result.sentiment}")
print(f"Rating: {result.rating}/5")
print(f"Key Points: {result.key_points}")
print(f"Recommended: {result.recommended}")
```

**Key Takeaway:** Pydantic + `response_format` guarantees structured, type-safe output from the LLM every time.

---

## Challenge 3 (Level 2): Tool Error Recovery

**Problem:**
Build an agent where one of the tools is flaky -- it fails 50% of the time. The agent should detect the failure, reason about it, and retry.

**Requirements:**
- Tool `fetch_data(source)` randomly succeeds or fails
- The agent should handle errors gracefully and retry up to 2 times per source
- If all retries fail, the agent should inform the user

**Starter Code:**
```python
import random

def fetch_data(source: str) -> str:
    """Simulated flaky tool - fails 50% of the time."""
    if random.random() < 0.5:
        raise ConnectionError(f"Failed to connect to {source}")
    return f"Data from {source}: [revenue: $1.2M, users: 50K, growth: 15%]"

# TODO: Build an agent that handles this gracefully
```

## Solution

```python
import openai
import json
import random
from dotenv import load_dotenv

load_dotenv()
client = openai.OpenAI()

random.seed(42)  # For reproducibility in testing

def fetch_data(source: str) -> str:
    if random.random() < 0.5:
        raise ConnectionError(f"Connection timeout: failed to reach {source}")
    return f"Data from {source}: revenue=$1.2M, users=50K, growth=15%"

tools = [
    {"type": "function", "function": {
        "name": "fetch_data",
        "description": "Fetch data from a data source. May fail due to network issues -- retry if it fails.",
        "parameters": {"type": "object", "properties": {
            "source": {"type": "string", "description": "Data source name (e.g., 'sales_db', 'analytics')"}
        }, "required": ["source"]}
    }}
]

def run_resilient_agent(question: str, max_steps: int = 8):
    messages = [
        {"role": "system", "content": """You are a data analyst agent. Use fetch_data to get information.
IMPORTANT: The data sources can be unreliable. If a fetch fails:
1. Note the error
2. Retry the same source (up to 2 retries)
3. If it still fails after retries, inform the user what data is unavailable."""},
        {"role": "user", "content": question}
    ]

    for step in range(max_steps):
        response = client.chat.completions.create(
            model="gpt-4o-mini", messages=messages, tools=tools, temperature=0
        )
        msg = response.choices[0].message
        messages.append(msg)

        if not msg.tool_calls:
            print(f"\nAgent: {msg.content}")
            return msg.content

        for tc in msg.tool_calls:
            args = json.loads(tc.function.arguments)
            print(f"  [fetch_data] source={args['source']}", end=" ")
            try:
                result = fetch_data(args["source"])
                print(f"-> SUCCESS")
            except ConnectionError as e:
                result = f"ERROR: {str(e)}. You may retry this source."
                print(f"-> FAILED")

            messages.append({"role": "tool", "tool_call_id": tc.id, "content": result})

run_resilient_agent("Get me the latest data from sales_db and analytics sources")
```

**Key Takeaway:** Feeding errors back to the LLM as tool results (not crashing) lets the agent reason about failures and self-correct.

---

## Challenge 4 (Level 2): Context Window Monitor

**Problem:**
Build a token counter that wraps an agent and warns when approaching the context window limit. Implement automatic conversation trimming.

**Requirements:**
- Approximate token counting (1 token ~ 4 characters)
- Warn at 80% capacity, trim at 90% capacity
- Trimming: summarize oldest messages, keep system prompt and recent messages
- Log token usage at each step

## Solution

```python
import openai
import json
from dotenv import load_dotenv

load_dotenv()
client = openai.OpenAI()

class TokenMonitor:
    def __init__(self, max_tokens: int = 10000, warn_pct: float = 0.8, trim_pct: float = 0.9):
        self.max_tokens = max_tokens
        self.warn_threshold = int(max_tokens * warn_pct)
        self.trim_threshold = int(max_tokens * trim_pct)

    def count_tokens(self, messages: list) -> int:
        total = 0
        for msg in messages:
            content = msg.get("content", "")
            if isinstance(content, str):
                total += len(content) // 4
            elif isinstance(content, list):  # Tool results can be lists
                total += sum(len(str(c)) // 4 for c in content)
        return total

    def check_and_trim(self, messages: list) -> list:
        tokens = self.count_tokens(messages)
        print(f"    [Tokens] {tokens}/{self.max_tokens} ({tokens/self.max_tokens:.0%})")

        if tokens >= self.trim_threshold:
            print("    [WARNING] Trimming conversation to stay within limits...")
            return self._trim(messages)
        elif tokens >= self.warn_threshold:
            print("    [WARNING] Approaching token limit!")

        return messages

    def _trim(self, messages: list) -> list:
        system_msgs = [m for m in messages if m.get("role") == "system"]
        other_msgs = [m for m in messages if m.get("role") != "system"]

        # Summarize the first half of non-system messages
        half = len(other_msgs) // 2
        to_summarize = other_msgs[:half]
        to_keep = other_msgs[half:]

        summary_text = "Previous conversation covered: " + "; ".join(
            m.get("content", "")[:50] for m in to_summarize if isinstance(m.get("content"), str)
        )

        return system_msgs + [{"role": "system", "content": f"[Summary] {summary_text}"}] + to_keep

# Usage in an agent loop
monitor = TokenMonitor(max_tokens=5000)

messages = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "Tell me about Python."}
]

for i in range(10):
    messages = monitor.check_and_trim(messages)
    response = client.chat.completions.create(
        model="gpt-4o-mini", messages=messages, temperature=0.3
    )
    msg = response.choices[0].message
    messages.append({"role": "assistant", "content": msg.content})
    messages.append({"role": "user", "content": f"Tell me more about topic {i+1}"})
    print(f"  Turn {i+1}: {msg.content[:60]}...")
```

**Key Takeaway:** Monitoring token usage prevents context overflow. In production, use exact token counting (via `tiktoken`) instead of the 4-chars approximation.

---

## Challenge 5 (Level 3): Full Agent with Memory + Tools + Structured Output

**Problem:**
Combine everything from Phase 1: build an agent that uses tools, maintains memory, and returns structured output.

**Scenario:** A personal finance agent that:
- Tracks expenses using a `record_expense(category, amount, description)` tool
- Retrieves spending summaries using a `get_summary(period)` tool
- Returns structured analysis using Pydantic models
- Remembers past conversations (conversation buffer with summarization)

**Requirements:**
- At least 2 tools with proper JSON schemas
- Pydantic model for the spending analysis output
- Conversation memory with max 6 messages before summarization
- Run a multi-turn conversation:
  1. "I spent $45 on groceries today"
  2. "Also $120 on a new jacket"
  3. "How much have I spent this week?"
  4. "What category am I spending the most on?"

## Solution

```python
import openai
import json
from pydantic import BaseModel
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()
client = openai.OpenAI()

# Expense store
expenses = []

def record_expense(category: str, amount: float, description: str) -> str:
    expense = {"category": category, "amount": amount, "description": description, "date": datetime.now().isoformat()}
    expenses.append(expense)
    return json.dumps({"status": "recorded", "expense": expense})

def get_summary(period: str = "week") -> str:
    total = sum(e["amount"] for e in expenses)
    by_category = {}
    for e in expenses:
        by_category[e["category"]] = by_category.get(e["category"], 0) + e["amount"]
    return json.dumps({"period": period, "total": total, "by_category": by_category, "count": len(expenses)})

tools = [
    {"type": "function", "function": {
        "name": "record_expense",
        "description": "Record a new expense. Use when the user mentions spending money.",
        "parameters": {"type": "object", "properties": {
            "category": {"type": "string", "enum": ["groceries", "clothing", "dining", "transport", "entertainment", "other"]},
            "amount": {"type": "number", "description": "Amount in dollars"},
            "description": {"type": "string", "description": "Brief description"}
        }, "required": ["category", "amount", "description"]}
    }},
    {"type": "function", "function": {
        "name": "get_summary",
        "description": "Get a spending summary. Use when user asks about total spending or analysis.",
        "parameters": {"type": "object", "properties": {
            "period": {"type": "string", "enum": ["today", "week", "month"], "default": "week"}
        }}
    }},
]

tool_handlers = {
    "record_expense": record_expense,
    "get_summary": get_summary,
}

class ConversationBuffer:
    def __init__(self, max_messages: int = 6):
        self.max = max_messages
        self.messages = []
        self.summary = ""

    def add(self, msg: dict):
        self.messages.append(msg)
        if len(self.messages) > self.max:
            half = len(self.messages) // 2
            old_text = "; ".join(m.get("content", "")[:40] for m in self.messages[:half] if isinstance(m.get("content"), str))
            self.summary = f"Earlier: {old_text}"
            self.messages = self.messages[half:]

    def get_messages(self, system_prompt: str) -> list:
        msgs = [{"role": "system", "content": system_prompt}]
        if self.summary:
            msgs.append({"role": "system", "content": f"[Memory] {self.summary}"})
        msgs.extend(self.messages)
        return msgs

buffer = ConversationBuffer(max_messages=6)

def chat(user_input: str):
    buffer.add({"role": "user", "content": user_input})
    print(f"\nUser: {user_input}")

    messages = buffer.get_messages(
        "You are a personal finance assistant. Track expenses and provide spending analysis. Use tools for all data operations."
    )

    for _ in range(5):
        response = client.chat.completions.create(
            model="gpt-4o-mini", messages=messages, tools=tools, temperature=0
        )
        msg = response.choices[0].message
        messages.append(msg)

        if not msg.tool_calls:
            buffer.add({"role": "assistant", "content": msg.content})
            print(f"Assistant: {msg.content}")
            return msg.content

        for tc in msg.tool_calls:
            name = tc.function.name
            args = json.loads(tc.function.arguments)
            print(f"  [{name}] {args}")
            result = tool_handlers[name](**args)
            print(f"  -> {result}")
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": result})

# Run the multi-turn conversation
chat("I spent $45 on groceries today")
chat("Also $120 on a new jacket")
chat("How much have I spent this week?")
chat("What category am I spending the most on?")
```

**Key Takeaway:** A real agent combines all Phase 1 concepts: the agent loop, system prompts, tool use with schemas, structured data flow, and memory management working together.
