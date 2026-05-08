# 04: Multi-Step Tool Chains

## Overview

Real-world agent tasks rarely require just one tool call. Multi-step tool chains involve orchestrating sequences of tool calls where the output of one tool feeds into the next. This topic covers patterns for building reliable chains: sequential pipelines, parallel fan-out/fan-in, conditional branching, and error recovery across chain steps. Mastering tool chains is essential for building agents that accomplish complex, real-world workflows.

## Key Concepts

- **Sequential Chains**: Tool A output → Tool B input → Tool C input
- **Parallel Fan-Out/Fan-In**: Run multiple tools simultaneously, aggregate results
- **Conditional Branching**: Choose different tool paths based on intermediate results
- **Data Transformation**: Converting one tool's output format to another tool's input format
- **Chain Error Recovery**: Handling failures mid-chain without restarting everything
- **Orchestration Patterns**: How to manage complex multi-tool workflows

## Explanation

### Chain Patterns

```
1. SEQUENTIAL CHAIN
   [Search] → [Extract] → [Analyze] → [Report]

2. PARALLEL FAN-OUT / FAN-IN
   [Search API-A] ──┐
   [Search API-B] ──┤→ [Merge Results] → [Analyze]
   [Search API-C] ──┘

3. CONDITIONAL BRANCHING
                  ┌── [Path A: Simple Query] ── [Quick Answer]
   [Classify] ────┤
                  └── [Path B: Complex Query] ── [Deep Research] ── [Detailed Answer]

4. LOOP WITH CONDITION
   [Search] → [Check Quality] → Not enough? → [Search Again] → [Check] → Done? → [Answer]

5. MAP-REDUCE
   [Split Input] → [Process Chunk 1] ──┐
                  → [Process Chunk 2] ──┤→ [Combine] → [Final Output]
                  → [Process Chunk 3] ──┘
```

### Sequential Chain Design

The key challenge is **data transformation** between steps. Each tool has its own input/output format:

```python
# Step 1: Search returns raw text
search_result = "Paris has a population of 2.16 million..."

# Step 2: Extract needs structured data from that text
extracted = {"city": "Paris", "population": 2160000}

# Step 3: Calculator needs numbers
calculation = "2160000 / 105.4"  # population density

# The LLM handles these transformations naturally through tool calling
```

### Parallel Execution

When tools are independent, run them in parallel to save time:

```python
import asyncio

async def parallel_chain(queries: list):
    """Run multiple tool calls in parallel."""
    tasks = [asyncio.to_thread(search, q) for q in queries]
    results = await asyncio.gather(*tasks, return_exceptions=True)

    # Handle individual failures without failing the whole chain
    successful = [r for r in results if not isinstance(r, Exception)]
    failed = [r for r in results if isinstance(r, Exception)]

    return successful, failed
```

### Error Recovery Strategies

```
Strategy 1: RETRY
  [Tool A] → FAIL → [Retry Tool A] → Success → [Tool B]

Strategy 2: FALLBACK
  [Primary Tool] → FAIL → [Fallback Tool] → [Tool B]

Strategy 3: SKIP
  [Tool A] → FAIL → [Skip, Continue] → [Tool C with partial data]

Strategy 4: RE-PLAN
  [Tool A] → FAIL → [Ask LLM to re-plan] → [New Tool Chain]
```

### Agent-Managed vs Code-Managed Chains

| Approach | How It Works | Pros | Cons |
|----------|-------------|------|------|
| **Agent-Managed** | LLM decides the chain at runtime | Flexible, adapts to results | Less predictable, higher token cost |
| **Code-Managed** | Chain defined in code, LLM fills in details | Predictable, efficient | Less flexible |
| **Hybrid** | Code defines structure, LLM handles branching | Best of both | More complex to implement |

## Example

```python
import openai
import json
import asyncio
from concurrent.futures import ThreadPoolExecutor
from dotenv import load_dotenv

load_dotenv()

client = openai.OpenAI()

# ============================================================
# Tool Definitions
# ============================================================

def search_web(query: str) -> dict:
    """Simulate web search."""
    knowledge_base = {
        "python web frameworks": {
            "results": [
                {"title": "Django", "snippet": "Full-featured web framework. 77k GitHub stars. Battery-included approach."},
                {"title": "FastAPI", "snippet": "Modern async framework. 70k GitHub stars. Auto-generates OpenAPI docs."},
                {"title": "Flask", "snippet": "Lightweight micro-framework. 66k GitHub stars. Minimal and flexible."}
            ]
        },
        "django performance benchmarks": {
            "results": [
                {"title": "Django Benchmarks 2024", "snippet": "Handles ~2000 req/s. Sync by default, async support improving."}
            ]
        },
        "fastapi performance benchmarks": {
            "results": [
                {"title": "FastAPI Benchmarks 2024", "snippet": "Handles ~8000 req/s. Native async. One of the fastest Python frameworks."}
            ]
        },
        "flask performance benchmarks": {
            "results": [
                {"title": "Flask Benchmarks 2024", "snippet": "Handles ~3000 req/s. Lightweight but sync-only by default."}
            ]
        }
    }
    for key, value in knowledge_base.items():
        if any(word in query.lower() for word in key.split()):
            return value
    return {"results": [{"title": "No results", "snippet": f"No data found for: {query}"}]}

def extract_data(text: str, schema: str) -> dict:
    """Use LLM to extract structured data from text."""
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": f"Extract data from the text into this JSON schema: {schema}"},
            {"role": "user", "content": text}
        ]
    )
    return json.loads(response.choices[0].message.content)

def compare_items(items: list, criteria: list) -> dict:
    """Use LLM to compare items on given criteria."""
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": """Compare the items on the given criteria.
Return JSON: {"comparison": [{"item": name, "scores": {criterion: score_1_to_10}, "pros": [...], "cons": [...]}], "recommendation": "..."}"""},
            {"role": "user", "content": f"Items: {json.dumps(items)}\nCriteria: {json.dumps(criteria)}"}
        ]
    )
    return json.loads(response.choices[0].message.content)

def generate_report(data: dict, format_type: str = "markdown") -> str:
    """Generate a formatted report from structured data."""
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0.3,
        messages=[
            {"role": "system", "content": f"Generate a clear, well-structured {format_type} report from this data. Include all key findings."},
            {"role": "user", "content": json.dumps(data)}
        ]
    )
    return response.choices[0].message.content


# ============================================================
# Chain Orchestration
# ============================================================

class ToolChain:
    """Orchestrate multi-step tool chains with error handling."""

    def __init__(self):
        self.results = {}
        self.errors = []
        self.trace = []

    def log(self, step: str, status: str, data: any = None):
        entry = {"step": step, "status": status}
        if data:
            entry["data_preview"] = str(data)[:200]
        self.trace.append(entry)
        print(f"  [{status}] {step}")

    async def run_parallel(self, tasks: dict) -> dict:
        """Run multiple tasks in parallel. tasks = {name: (func, args)}"""
        results = {}

        async def run_one(name, func, args):
            try:
                result = await asyncio.to_thread(func, *args)
                results[name] = {"success": True, "data": result}
                self.log(f"Parallel: {name}", "OK")
            except Exception as e:
                results[name] = {"success": False, "error": str(e)}
                self.log(f"Parallel: {name}", "FAIL", str(e))
                self.errors.append({"step": name, "error": str(e)})

        await asyncio.gather(*[
            run_one(name, func, args) for name, (func, args) in tasks.items()
        ])

        return results

    def run_sequential(self, steps: list) -> dict:
        """Run steps sequentially. Each step is (name, func, args_func).
        args_func takes self.results and returns args for func."""
        for name, func, args_func in steps:
            try:
                args = args_func(self.results)
                result = func(*args) if isinstance(args, tuple) else func(args)
                self.results[name] = result
                self.log(name, "OK")
            except Exception as e:
                self.errors.append({"step": name, "error": str(e)})
                self.log(name, "FAIL", str(e))
                # Try to continue with remaining steps
                self.results[name] = None
        return self.results


# ============================================================
# Complete Example: Research and Compare Chain
# ============================================================

async def research_and_compare(topic: str):
    """Full chain: Search (parallel) → Extract → Compare → Report"""

    chain = ToolChain()
    print(f"\nResearch Chain: {topic}")
    print("=" * 60)

    # Step 1: Parallel search for each framework
    print("\n[Step 1: Parallel Search]")
    search_tasks = {
        "django_perf": (search_web, ("django performance benchmarks",)),
        "fastapi_perf": (search_web, ("fastapi performance benchmarks",)),
        "flask_perf": (search_web, ("flask performance benchmarks",)),
        "overview": (search_web, ("python web frameworks",)),
    }
    search_results = await chain.run_parallel(search_tasks)

    # Step 2: Extract structured data from search results
    print("\n[Step 2: Extract Data]")
    frameworks = []
    for name, result in search_results.items():
        if result["success"] and result["data"]["results"]:
            snippet = result["data"]["results"][0]["snippet"]
            extracted = extract_data(
                snippet,
                '{"name": "string", "requests_per_second": "number or null", "key_feature": "string"}'
            )
            frameworks.append(extracted)
            chain.log(f"Extract: {name}", "OK")

    chain.results["frameworks"] = frameworks
    print(f"  Extracted {len(frameworks)} frameworks")

    # Step 3: Compare frameworks
    print("\n[Step 3: Compare]")
    comparison = compare_items(
        frameworks,
        ["performance", "ease_of_use", "ecosystem", "async_support", "documentation"]
    )
    chain.results["comparison"] = comparison
    chain.log("Compare", "OK")

    # Step 4: Generate report
    print("\n[Step 4: Generate Report]")
    report = generate_report({
        "topic": topic,
        "frameworks": frameworks,
        "comparison": comparison,
    })
    chain.results["report"] = report
    chain.log("Report", "OK")

    # Print results
    print("\n" + "=" * 60)
    print("FINAL REPORT:")
    print("=" * 60)
    print(report)

    print(f"\n[Chain Complete] Steps: {len(chain.trace)}, Errors: {len(chain.errors)}")
    return report


if __name__ == "__main__":
    asyncio.run(research_and_compare(
        "Best Python web framework for a high-performance REST API"
    ))
```

## Exercise

### Build a Data Pipeline Agent

Create an agent that processes data through a multi-step tool chain:

**Scenario:** You're building an agent that analyzes a company's data.

1. **Tools to implement:**
   - `fetch_data(source: str)` -- Fetch data from a source (simulate with sample data)
   - `clean_data(data: list)` -- Remove nulls, fix formats, deduplicate
   - `analyze_data(data: list, analysis_type: str)` -- Run analysis (aggregate, trend, anomaly)
   - `visualize(data: dict)` -- Generate a text-based chart/table
   - `summarize(findings: list)` -- Create an executive summary

2. **Chain to implement:**
   ```
   [Fetch Sales Data]  ──┐
   [Fetch Customer Data] ─┤→ [Clean Both] → [Analyze: Trends] ──┐
                          │                → [Analyze: Anomalies]─┤→ [Summarize] → [Report]
                          │                                       │
   [Fetch Market Data] ───┘→ [Clean]     → [Analyze: Compare]  ──┘
   ```

3. **Requirements:**
   - Implement proper error handling at each step
   - If a data source fails, continue with available data
   - Log the full chain trace (step name, status, timing)
   - Support both sequential and parallel execution

4. **Bonus:** Add a "chain monitor" that tracks:
   - Total execution time
   - Tokens used per step
   - Success/failure rate

<details>
<summary>Hint</summary>
Use the `ToolChain` class from the example as a starting point. For parallel steps, use `asyncio.gather()`. For error recovery, wrap each step in try/except and store partial results. The key insight is that `analyze_data` steps can run in parallel since they're independent, but `summarize` must wait for all analyses to complete. Use `time.time()` to track execution timing.
</details>

## What's Next

With all core agent patterns mastered (ReAct, Planning, Reflection, Tool Chains), you're ready to start building with real frameworks. Phase 3 begins with LangGraph -- a powerful framework for building stateful, graph-based agent workflows.
