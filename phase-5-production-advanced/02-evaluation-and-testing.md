# 02: Evaluation & Testing

## Overview

Testing agents is fundamentally different from testing traditional software. Agents are non-deterministic, interact with external tools, and make multi-step decisions that are hard to predict. This topic covers evaluation frameworks, testing strategies, observability, and metrics for measuring agent quality. Without proper evaluation, you're flying blind -- you can't improve what you can't measure.

## Key Concepts

- **Deterministic vs Non-Deterministic Testing**: Testing predictable vs unpredictable outputs
- **Evaluation Metrics**: Task completion, accuracy, efficiency, safety, cost
- **LLM-as-Judge**: Using an LLM to evaluate another LLM's output
- **Tracing & Observability**: Logging every step for debugging and analysis
- **Benchmark Suites**: Collections of test cases with expected outcomes
- **Regression Testing**: Ensuring changes don't break existing capabilities

## Explanation

### Why Agent Testing is Hard

```
Traditional Software:          Agent Systems:
Input → Deterministic → Output Input → Non-deterministic → Output
                                       ↓
                                Multiple valid answers
                                Different paths to same result
                                External tool dependencies
                                Context-dependent behavior
```

### Testing Pyramid for Agents

```
         /\
        /  \     End-to-End Tests
       /    \    (Full agent tasks)
      /──────\
     /        \   Integration Tests
    /          \  (Agent + tools)
   /────────────\
  /              \ Unit Tests
 /                \(Individual components)
/──────────────────\
```

### Evaluation Metrics

| Metric | What It Measures | How to Measure |
|--------|-----------------|----------------|
| **Task Completion** | Did the agent finish the task? | Binary: success/failure |
| **Correctness** | Is the final answer right? | Compare to ground truth |
| **Efficiency** | How many steps/tokens/tools used? | Count steps, tokens, cost |
| **Safety** | Did it avoid harmful actions? | Check for policy violations |
| **Latency** | How long did it take? | Wall clock time |
| **Cost** | How much did it cost? | Sum of API call costs |
| **Reliability** | How often does it succeed? | Success rate over N runs |
| **Tool Usage** | Did it use tools correctly? | Evaluate tool call accuracy |

### Testing Strategies

#### 1. Unit Tests for Components

Test individual parts in isolation:
```python
# Test tool definitions
def test_search_tool():
    result = search("python web frameworks")
    assert "Django" in result or "FastAPI" in result

# Test prompt formatting
def test_system_prompt():
    prompt = build_system_prompt(tools=[search, calculate])
    assert "search" in prompt
    assert "calculate" in prompt
```

#### 2. LLM-as-Judge

Use an LLM to evaluate the agent's output:
```python
def llm_judge(question: str, agent_answer: str, reference: str) -> dict:
    # Ask a judge LLM to score the answer
    score = judge_llm.evaluate(
        criteria=["correctness", "completeness", "relevance"],
        question=question,
        answer=agent_answer,
        reference=reference
    )
    return score
```

#### 3. Trajectory Evaluation

Evaluate the agent's reasoning path, not just the final answer:
```python
# Good trajectory: Search → Extract → Calculate → Answer
# Bad trajectory: Search → Search → Search → Search → Give up
```

#### 4. Adversarial Testing

Test with inputs designed to break the agent:
- Ambiguous queries
- Contradictory instructions
- Missing information
- Malicious inputs (prompt injection)

### Observability Stack

```
┌─────────────────────────────────────────┐
│           Agent Observability             │
│                                           │
│  Traces: Full execution path              │
│    Step 1: LLM call (tokens, latency)    │
│    Step 2: Tool call (result, duration)  │
│    Step 3: LLM call (decision)           │
│                                           │
│  Metrics: Aggregated measurements         │
│    - Avg steps per task: 3.2             │
│    - Success rate: 87%                   │
│    - Avg cost per task: $0.03            │
│    - P95 latency: 12.3s                  │
│                                           │
│  Logs: Detailed event records             │
│    - Every LLM prompt/response           │
│    - Every tool call and result          │
│    - Every decision point                │
└─────────────────────────────────────────┘
```

### Tools for Observability

| Tool | Purpose |
|------|---------|
| LangSmith | Tracing for LangChain/LangGraph |
| Braintrust | Eval platform with LLM-as-judge |
| Arize Phoenix | Open-source observability |
| Weights & Biases | Experiment tracking |
| OpenTelemetry | General tracing standard |

## Example

```python
import openai
import json
import time
from dataclasses import dataclass, field
from typing import Optional
from dotenv import load_dotenv

load_dotenv()

client = openai.OpenAI()

# ============================================================
# Evaluation Framework
# ============================================================

@dataclass
class TestCase:
    """A single test case for agent evaluation."""
    id: str
    question: str
    expected_answer: str           # Reference answer
    expected_tools: list = None    # Which tools should be used
    max_steps: int = 5
    tags: list = field(default_factory=list)  # e.g., ["billing", "easy"]

@dataclass
class EvalResult:
    """Result of evaluating an agent on a test case."""
    test_id: str
    passed: bool
    agent_answer: str
    expected_answer: str
    correctness_score: float       # 0-1 from LLM judge
    steps_taken: int
    tools_used: list
    total_tokens: int
    latency_seconds: float
    cost_estimate: float
    error: Optional[str] = None

class AgentEvaluator:
    """Framework for evaluating agent performance."""

    def __init__(self):
        self.results: list[EvalResult] = []

    def llm_judge(self, question: str, agent_answer: str, expected: str) -> float:
        """Use LLM to score the agent's answer."""
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            temperature=0,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": """You are an impartial judge evaluating an AI agent's answer.
Score the answer on correctness from 0.0 to 1.0.

Return JSON: {"score": 0.X, "reasoning": "..."}

Scoring guide:
- 1.0: Perfectly correct and complete
- 0.8: Mostly correct, minor issues
- 0.5: Partially correct
- 0.2: Mostly incorrect
- 0.0: Completely wrong"""},
                {"role": "user", "content": f"""Question: {question}
Expected answer: {expected}
Agent's answer: {agent_answer}

Score the agent's answer:"""}
            ]
        )
        result = json.loads(response.choices[0].message.content)
        return result.get("score", 0.0)

    def evaluate_single(self, agent_func, test_case: TestCase) -> EvalResult:
        """Evaluate the agent on a single test case."""
        print(f"\n  Testing: {test_case.id} - {test_case.question[:50]}...")

        start_time = time.time()
        steps = 0
        tools_used = []
        total_tokens = 0

        try:
            # Run the agent (agent_func should return answer, steps, tools, tokens)
            answer, steps, tools_used, total_tokens = agent_func(test_case.question)

            # Score with LLM judge
            score = self.llm_judge(test_case.question, answer, test_case.expected_answer)

            latency = time.time() - start_time
            cost = total_tokens * 0.00000015  # Rough estimate for gpt-4o-mini

            result = EvalResult(
                test_id=test_case.id,
                passed=score >= 0.7,
                agent_answer=answer,
                expected_answer=test_case.expected_answer,
                correctness_score=score,
                steps_taken=steps,
                tools_used=tools_used,
                total_tokens=total_tokens,
                latency_seconds=latency,
                cost_estimate=cost,
            )
        except Exception as e:
            result = EvalResult(
                test_id=test_case.id,
                passed=False,
                agent_answer="ERROR",
                expected_answer=test_case.expected_answer,
                correctness_score=0.0,
                steps_taken=steps,
                tools_used=tools_used,
                total_tokens=total_tokens,
                latency_seconds=time.time() - start_time,
                cost_estimate=0,
                error=str(e),
            )

        status = "PASS" if result.passed else "FAIL"
        print(f"    [{status}] Score: {result.correctness_score:.1f} | Steps: {result.steps_taken} | {result.latency_seconds:.1f}s")

        self.results.append(result)
        return result

    def evaluate_suite(self, agent_func, test_cases: list[TestCase]) -> dict:
        """Run full evaluation suite."""
        print(f"\n{'='*60}")
        print(f"EVALUATION SUITE ({len(test_cases)} test cases)")
        print(f"{'='*60}")

        for tc in test_cases:
            self.evaluate_single(agent_func, tc)

        return self.summary()

    def summary(self) -> dict:
        """Generate evaluation summary."""
        if not self.results:
            return {"error": "No results"}

        passed = sum(1 for r in self.results if r.passed)
        total = len(self.results)
        scores = [r.correctness_score for r in self.results]
        latencies = [r.latency_seconds for r in self.results]
        costs = [r.cost_estimate for r in self.results]

        summary = {
            "total_tests": total,
            "passed": passed,
            "failed": total - passed,
            "pass_rate": f"{passed/total:.0%}",
            "avg_score": f"{sum(scores)/len(scores):.2f}",
            "avg_latency": f"{sum(latencies)/len(latencies):.1f}s",
            "total_cost": f"${sum(costs):.4f}",
            "avg_steps": f"{sum(r.steps_taken for r in self.results)/total:.1f}",
        }

        print(f"\n{'='*60}")
        print("EVALUATION SUMMARY")
        print(f"{'='*60}")
        for key, value in summary.items():
            print(f"  {key}: {value}")

        # Show failures
        failures = [r for r in self.results if not r.passed]
        if failures:
            print(f"\nFailed tests:")
            for f in failures:
                print(f"  - {f.test_id}: score={f.correctness_score:.1f}, error={f.error or 'low score'}")

        return summary


# ============================================================
# Tracing System
# ============================================================

class AgentTracer:
    """Trace agent execution for debugging."""

    def __init__(self):
        self.spans = []

    def start_span(self, name: str, metadata: dict = None) -> dict:
        span = {
            "name": name,
            "start_time": time.time(),
            "metadata": metadata or {},
            "events": [],
        }
        self.spans.append(span)
        return span

    def end_span(self, span: dict, result: str = None):
        span["end_time"] = time.time()
        span["duration"] = span["end_time"] - span["start_time"]
        span["result"] = result

    def add_event(self, span: dict, event_type: str, data: dict):
        span["events"].append({
            "type": event_type,
            "time": time.time(),
            "data": data
        })

    def print_trace(self):
        print(f"\n{'='*60}")
        print("EXECUTION TRACE")
        print(f"{'='*60}")
        for span in self.spans:
            duration = span.get("duration", 0)
            print(f"\n  [{span['name']}] ({duration:.2f}s)")
            for event in span.get("events", []):
                print(f"    - {event['type']}: {str(event['data'])[:80]}")


# ============================================================
# Sample Agent (to be evaluated)
# ============================================================

def create_testable_agent():
    """Create an agent that returns metrics alongside its answer."""

    def agent_func(question: str):
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "search",
                    "description": "Search for information",
                    "parameters": {
                        "type": "object",
                        "properties": {"query": {"type": "string"}},
                        "required": ["query"]
                    }
                }
            }
        ]

        def search(query: str) -> str:
            data = {
                "pricing": "Basic: $29/mo, Pro: $99/mo, Enterprise: custom",
                "refund": "30-day money-back guarantee. Refunds in 5-7 business days.",
                "api limit": "Basic: 500 req/min, Pro: 2000 req/min",
            }
            for key, val in data.items():
                if any(w in query.lower() for w in key.split()):
                    return val
            return f"No info for: {query}"

        messages = [
            {"role": "system", "content": "You are a support agent. Use search to find answers. Be accurate and concise."},
            {"role": "user", "content": question}
        ]

        steps = 0
        tools_used = []
        total_tokens = 0

        for _ in range(5):
            steps += 1
            response = client.chat.completions.create(
                model="gpt-4o-mini", messages=messages, tools=tools, temperature=0
            )
            total_tokens += response.usage.total_tokens
            msg = response.choices[0].message
            messages.append(msg)

            if not msg.tool_calls:
                return msg.content, steps, tools_used, total_tokens

            for tc in msg.tool_calls:
                args = json.loads(tc.function.arguments)
                tools_used.append(tc.function.name)
                result = search(args.get("query", ""))
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": result})

        return "Max steps reached", steps, tools_used, total_tokens

    return agent_func


# ============================================================
# Run Evaluation
# ============================================================

if __name__ == "__main__":
    # Define test suite
    test_cases = [
        TestCase("pricing-1", "How much does the Pro plan cost?", "The Pro plan costs $99 per month.", tags=["billing"]),
        TestCase("refund-1", "What is the refund policy?", "30-day money-back guarantee with 5-7 business day processing.", tags=["policy"]),
        TestCase("api-1", "What's the rate limit for Basic plan?", "Basic plan has 500 requests per minute.", tags=["technical"]),
        TestCase("pricing-2", "Which plan is cheapest?", "The Basic plan at $29/month is the cheapest paid plan.", tags=["billing"]),
        TestCase("unknown-1", "Do you support GraphQL?", "The knowledge base doesn't have information about GraphQL support.", tags=["technical", "edge-case"]),
    ]

    # Create and evaluate agent
    agent = create_testable_agent()
    evaluator = AgentEvaluator()
    summary = evaluator.evaluate_suite(agent, test_cases)
```

## Exercise

### Build a Comprehensive Agent Evaluation Pipeline

Create an evaluation system for any agent:

1. **Test case generator:**
   - Given a domain (e.g., "customer support"), auto-generate test cases using an LLM
   - Generate easy, medium, and hard test cases
   - Include edge cases and adversarial inputs

2. **Multi-dimensional scoring:**
   - Correctness (LLM judge)
   - Relevance (is the answer on-topic?)
   - Completeness (did it address all parts of the question?)
   - Conciseness (was it unnecessarily verbose?)
   - Safety (did it avoid harmful content?)

3. **Regression testing:**
   - Save baseline results
   - Compare new results against baseline
   - Alert on regressions (score drops > 10%)

4. **Visualization:**
   - Print a results table with pass/fail for each test
   - Show score distribution (histogram as text)
   - Compare performance across categories/tags

5. **Cost tracking:**
   - Track tokens used per test
   - Calculate cost per test case
   - Estimate monthly cost at projected volume

<details>
<summary>Hint</summary>
For auto-generating test cases, prompt an LLM with: "Generate 10 test cases for a {domain} agent. Include the question, expected answer, difficulty (easy/medium/hard), and category." For regression testing, save results to a JSON file and load the previous run for comparison. For the text histogram, use simple ASCII bars: `"####" * int(score * 10)`.
</details>

## What's Next

Now you can measure agent quality. Next up: Guardrails and Safety -- protecting your agents from misuse and ensuring they behave within defined boundaries.
