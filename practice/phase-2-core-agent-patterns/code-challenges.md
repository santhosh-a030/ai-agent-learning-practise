# Code Challenges: AI Agentic Development -- Phase 2 (Core Agent Patterns)

## Challenge 1 (Level 1): Minimal ReAct Agent

**Problem:**
Implement a ReAct agent using native tool calling (modern approach). The agent should search for information and use a calculator to answer: "What is 15% of the GDP of France?"

**Starter Code:**
```python
# Tools: search(query), calculate(expression)
# Implement the agent loop with thought logging
```

**Expected Behavior:**
1. Agent searches for GDP of France
2. Observes: ~$3.05 trillion
3. Calculates: 3050000000000 * 0.15
4. Returns: $457.5 billion

## Solution

```python
import openai
import json
from dotenv import load_dotenv

load_dotenv()
client = openai.OpenAI()

def search(query: str) -> str:
    data = {"gdp of france": "The GDP of France is approximately $3.05 trillion USD (2023)."}
    for k, v in data.items():
        if any(w in query.lower() for w in k.split()):
            return v
    return "No data found."

def calculate(expression: str) -> str:
    try:
        return str(eval(expression))
    except Exception as e:
        return f"Error: {e}"

tools = [
    {"type": "function", "function": {"name": "search", "description": "Search for factual information",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}}},
    {"type": "function", "function": {"name": "calculate", "description": "Evaluate a math expression",
        "parameters": {"type": "object", "properties": {"expression": {"type": "string"}}, "required": ["expression"]}}},
]

tool_map = {"search": search, "calculate": calculate}

messages = [
    {"role": "system", "content": "You are a research assistant. Think step by step. Explain your reasoning before each tool call."},
    {"role": "user", "content": "What is 15% of the GDP of France?"}
]

for step in range(5):
    response = client.chat.completions.create(model="gpt-4o-mini", messages=messages, tools=tools, temperature=0)
    msg = response.choices[0].message

    if msg.content:
        print(f"Thought: {msg.content}")

    if not msg.tool_calls:
        print(f"\nAnswer: {msg.content}")
        break

    messages.append(msg)
    for tc in msg.tool_calls:
        args = json.loads(tc.function.arguments)
        result = tool_map[tc.function.name](**args)
        print(f"Action: {tc.function.name}({args}) -> {result}")
        messages.append({"role": "tool", "tool_call_id": tc.id, "content": result})
```

**Key Takeaway:** Modern ReAct uses native tool calling, with reasoning in the content field and actions in tool_calls.

---

## Challenge 2 (Level 1): Simple Plan Generator

**Problem:**
Write a function that takes a task description and returns a structured plan using LLM. The plan should have steps with dependencies.

**Expected output format:**
```json
{
    "steps": [
        {"id": 1, "action": "research", "detail": "...", "depends_on": []},
        {"id": 2, "action": "analyze", "detail": "...", "depends_on": [1]}
    ]
}
```

## Solution

```python
import openai
import json
from dotenv import load_dotenv

load_dotenv()
client = openai.OpenAI()

def create_plan(task: str) -> dict:
    response = client.chat.completions.create(
        model="gpt-4o-mini", temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": """Create an execution plan. Return JSON:
{
    "task": "original task",
    "steps": [
        {"id": 1, "action": "research|analyze|write|review", "detail": "specific task", "depends_on": []}
    ]
}
Each step should be small and specific. Mark dependencies correctly."""},
            {"role": "user", "content": f"Plan for: {task}"}
        ]
    )
    plan = json.loads(response.choices[0].message.content)

    print(f"Plan for: {plan['task']}")
    for s in plan["steps"]:
        deps = f" (after: {s['depends_on']})" if s["depends_on"] else ""
        print(f"  Step {s['id']}: [{s['action']}] {s['detail']}{deps}")

    return plan

create_plan("Write a comparison of PostgreSQL vs MongoDB for a new e-commerce project")
```

**Key Takeaway:** Structured JSON output + clear system prompts make plan generation reliable and parseable.

---

## Challenge 3 (Level 2): Critique-Revise Loop

**Problem:**
Implement a generate-critique-revise loop for writing. Generate a product description, critique it, revise based on feedback, and repeat until score >= 8.

**Requirements:**
- Generator and critic use different system prompts
- Critic returns JSON with score and specific feedback
- Max 3 iterations
- Print scores at each iteration to show improvement

## Solution

```python
import openai
import json
from dotenv import load_dotenv

load_dotenv()
client = openai.OpenAI()

def generate(task: str, feedback: str = "") -> str:
    prompt = task
    if feedback:
        prompt += f"\n\nPrevious feedback to address:\n{feedback}"

    response = client.chat.completions.create(
        model="gpt-4o-mini", temperature=0.4,
        messages=[
            {"role": "system", "content": "You are a skilled copywriter. Write compelling, concise product descriptions. 100-150 words."},
            {"role": "user", "content": prompt}
        ]
    )
    return response.choices[0].message.content

def critique(text: str, task: str) -> dict:
    response = client.chat.completions.create(
        model="gpt-4o-mini", temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": """Critique this product description on:
- clarity (1-10): Is it easy to understand?
- persuasion (1-10): Does it make you want to buy?
- specificity (1-10): Does it include concrete details/benefits?
- conciseness (1-10): Is it the right length, no fluff?

Return JSON: {"scores": {"clarity": N, "persuasion": N, "specificity": N, "conciseness": N}, "overall": N, "feedback": ["issue 1", "issue 2"], "is_good": true/false}
Set is_good=true if overall >= 8."""},
            {"role": "user", "content": f"Task: {task}\n\nDescription:\n{text}"}
        ]
    )
    return json.loads(response.choices[0].message.content)

def reflection_loop(task: str, max_iter: int = 3):
    print(f"Task: {task}\n")

    text = generate(task)

    for i in range(max_iter):
        print(f"--- Iteration {i+1} ---")
        review = critique(text, task)
        print(f"Scores: {review['scores']} | Overall: {review['overall']}")

        if review.get("is_good"):
            print(f"\nAPPROVED (iteration {i+1})")
            print(f"\nFinal:\n{text}")
            return text

        print(f"Feedback: {review['feedback']}")
        text = generate(task, "\n".join(review["feedback"]))

    print(f"\nFinal (max iterations):\n{text}")
    return text

reflection_loop("Write a product description for a noise-cancelling wireless headphone aimed at remote workers")
```

**Key Takeaway:** Using a separate critic (different prompt) catches issues the generator misses, and structured scoring enables automated quality gates.

---

## Challenge 4 (Level 2): Async Parallel Tool Chain

**Problem:**
Build a tool chain that fetches data from 3 APIs in parallel, processes each result, and combines them into a report. Use `asyncio` for parallelism.

**Requirements:**
- 3 simulated API calls (different latencies)
- Use `asyncio.gather(return_exceptions=True)` for fault tolerance
- Time the parallel execution vs what sequential would take
- Handle 1 failing source gracefully

## Solution

```python
import asyncio
import time
import random

random.seed(42)

async def fetch_api(name: str, latency: float, fail_rate: float = 0) -> dict:
    """Simulated API call with configurable latency and failure rate."""
    await asyncio.sleep(latency)
    if random.random() < fail_rate:
        raise ConnectionError(f"{name} unavailable")
    return {"source": name, "data": f"data_from_{name}", "latency": latency}

async def process(result: dict) -> dict:
    """Process a single API result."""
    await asyncio.sleep(0.1)
    return {**result, "processed": True, "summary": f"Analyzed {result['source']}"}

async def run_parallel_chain():
    start = time.time()

    # Step 1: Parallel fetch (fan-out)
    print("[1] Fetching from 3 APIs in parallel...")
    results = await asyncio.gather(
        fetch_api("sales_api", latency=1.0),
        fetch_api("users_api", latency=0.8),
        fetch_api("market_api", latency=1.2, fail_rate=0.5),
        return_exceptions=True,
    )

    # Separate successes and failures
    successes = [r for r in results if not isinstance(r, Exception)]
    failures = [r for r in results if isinstance(r, Exception)]

    print(f"  Success: {len(successes)}, Failed: {len(failures)}")
    for f in failures:
        print(f"  Error: {f}")

    # Step 2: Parallel process (independent)
    print("[2] Processing results in parallel...")
    processed = await asyncio.gather(*[process(r) for r in successes])

    # Step 3: Combine (fan-in)
    print("[3] Combining results...")
    report = {
        "sources_used": len(processed),
        "sources_failed": len(failures),
        "results": [p["summary"] for p in processed],
    }

    elapsed = time.time() - start
    sequential_time = sum(r.get("latency", 0) for r in successes) + 0.1 * len(successes)

    print(f"\n[Report] {report}")
    print(f"[Timing] Parallel: {elapsed:.2f}s | Sequential would be: ~{sequential_time:.1f}s")
    print(f"[Speedup] {sequential_time/elapsed:.1f}x faster")

asyncio.run(run_parallel_chain())
```

**Key Takeaway:** `asyncio.gather(return_exceptions=True)` lets parallel chains survive individual failures. Always separate successes from exceptions.

---

## Challenge 5 (Level 3): Full ReAct + Reflection Hybrid

**Problem:**
Build an agent that uses ReAct for information gathering and Reflection for output quality. The agent researches a topic (ReAct), drafts a response, then self-critiques and revises (Reflection).

**Scenario:** "What are the pros and cons of microservices vs monoliths for a startup?"

**Requirements:**
- Phase 1 (ReAct): Search for info, gather at least 2 sources
- Phase 2 (Reflection): Draft answer → Critique on accuracy, completeness, balance → Revise if score < 8
- Print the full trace: searches, draft, critique scores, revisions

## Solution

```python
import openai
import json
from dotenv import load_dotenv

load_dotenv()
client = openai.OpenAI()

KNOWLEDGE = {
    "microservices pros": "Pros: independent scaling, technology diversity, team autonomy, fault isolation, easier CI/CD per service.",
    "microservices cons": "Cons: operational complexity, distributed system challenges, network latency, data consistency issues, higher infrastructure cost.",
    "monolith pros": "Pros: simpler development, easier debugging, lower operational overhead, straightforward deployment, better for small teams.",
    "monolith cons": "Cons: scaling limitations, technology lock-in, slower deployments as it grows, single point of failure, harder to maintain at scale.",
    "startup architecture": "For startups: monolith-first approach recommended by experts like Martin Fowler. Start simple, extract services when needed.",
}

def search(query: str) -> str:
    results = [v for k, v in KNOWLEDGE.items() if any(w in query.lower() for w in k.split())]
    return " ".join(results) if results else "No results."

# Phase 1: ReAct - Gather information
def react_research(question: str) -> list:
    tools = [{"type": "function", "function": {
        "name": "search", "description": "Search for architecture information",
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}
    }}]

    messages = [
        {"role": "system", "content": "Research the topic. Search for multiple aspects. Explain your reasoning."},
        {"role": "user", "content": question}
    ]
    findings = []

    print("[REACT PHASE]")
    for step in range(6):
        response = client.chat.completions.create(model="gpt-4o-mini", messages=messages, tools=tools, temperature=0)
        msg = response.choices[0].message

        if msg.content:
            print(f"  Thought: {msg.content[:100]}...")

        if not msg.tool_calls:
            break

        messages.append(msg)
        for tc in msg.tool_calls:
            args = json.loads(tc.function.arguments)
            result = search(args["query"])
            findings.append(result)
            print(f"  Search: '{args['query']}' -> {result[:80]}...")
            messages.append({"role": "tool", "tool_call_id": tc.id, "content": result})

    return findings

# Phase 2: Reflection - Draft and improve
def reflect_and_write(question: str, findings: list) -> str:
    context = "\n".join(f"- {f}" for f in findings)

    # Generate draft
    response = client.chat.completions.create(
        model="gpt-4o-mini", temperature=0.3,
        messages=[
            {"role": "system", "content": "Write a thorough, balanced analysis based on the research findings. Use markdown."},
            {"role": "user", "content": f"Question: {question}\n\nResearch findings:\n{context}"}
        ]
    )
    draft = response.choices[0].message.content

    print(f"\n[REFLECTION PHASE]")
    for iteration in range(3):
        # Critique
        critique_resp = client.chat.completions.create(
            model="gpt-4o-mini", temperature=0,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": 'Rate this analysis. Return JSON: {"accuracy": 1-10, "completeness": 1-10, "balance": 1-10, "overall": 1-10, "issues": [...], "is_good": true/false}'},
                {"role": "user", "content": f"Question: {question}\n\nAnalysis:\n{draft}"}
            ]
        )
        critique = json.loads(critique_resp.choices[0].message.content)
        print(f"  Iteration {iteration+1} - Score: {critique['overall']}/10 (acc:{critique['accuracy']}, comp:{critique['completeness']}, bal:{critique['balance']})")

        if critique.get("is_good") or critique["overall"] >= 8:
            print(f"  APPROVED")
            return draft

        # Revise
        print(f"  Issues: {critique['issues']}")
        response = client.chat.completions.create(
            model="gpt-4o-mini", temperature=0.3,
            messages=[
                {"role": "system", "content": "Revise the analysis addressing all feedback. Keep the good parts, fix the issues."},
                {"role": "user", "content": f"Original:\n{draft}\n\nFeedback:\n{json.dumps(critique['issues'])}"}
            ]
        )
        draft = response.choices[0].message.content

    return draft

# Run the hybrid agent
question = "What are the pros and cons of microservices vs monoliths for a startup?"
findings = react_research(question)
final = reflect_and_write(question, findings)
print(f"\n{'='*60}\nFINAL ANSWER:\n{'='*60}\n{final}")
```

**Key Takeaway:** Combining patterns (ReAct for gathering + Reflection for quality) produces better results than either alone. Use ReAct when you need external information, Reflection when you need output quality.
