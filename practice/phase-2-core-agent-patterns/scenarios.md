# Practice Scenarios: AI Agentic Development -- Phase 2 (Core Agent Patterns)

## Scenario 1: ReAct Research Agent

**Context:** A product manager needs to quickly research competitors before a meeting. They need an agent that can search for information, reason about what it finds, and produce a summary.

**Your Task:**
Build a ReAct agent that answers multi-step research questions by interleaving Thought, Action, and Observation.

**Requirements:**
- Implement the classic Thought -> Action -> Observation loop
- Use a `search(query)` tool with a simulated knowledge base
- Print the full trace showing each Thought/Action/Observation
- Stop when the agent has enough information (uses `finish()` action)
- Test with: "Compare the pricing models of Slack and Microsoft Teams for a 50-person startup"

**Hint:** Use a `stop=["Observation:"]` parameter to pause the LLM before observations.

---

## Solution

```python
import openai
import json
import re
from dotenv import load_dotenv

load_dotenv()
client = openai.OpenAI()

KNOWLEDGE = {
    "slack pricing": "Slack: Free ($0), Pro ($8.75/user/mo), Business+ ($12.50/user/mo), Enterprise Grid (custom).",
    "teams pricing": "Microsoft Teams: Free, Essentials ($4/user/mo), Business Basic ($6/user/mo), Business Standard ($12.50/user/mo).",
    "slack features": "Slack offers channels, DMs, file sharing, 2200+ app integrations, huddles, clips, and canvas.",
    "teams features": "Teams includes chat, video meetings, Office 365 integration, SharePoint, and Copilot AI.",
    "slack vs teams": "Slack excels at integrations and developer experience. Teams wins on price for Office 365 users.",
}

def search(query: str) -> str:
    results = []
    for key, val in KNOWLEDGE.items():
        if any(w in query.lower() for w in key.split()):
            results.append(val)
    return " ".join(results) if results else f"No results for: {query}"

def finish(answer: str) -> str:
    return f"FINAL:{answer}"

REACT_PROMPT = """You are a research analyst. Answer questions by searching for information step by step.

Tools:
- search(query): Search for information
- finish(answer): Return final answer

Format for EVERY step:
Thought: <your reasoning>
Action: <tool_name>(<arguments>)

Wait for Observation before continuing. When done:
Thought: I have enough information.
Action: finish(<final answer>)"""

def run_react(question: str, max_steps: int = 8):
    messages = [
        {"role": "system", "content": REACT_PROMPT},
        {"role": "user", "content": question}
    ]
    print(f"Question: {question}\n")

    for step in range(max_steps):
        response = client.chat.completions.create(
            model="gpt-4o-mini", messages=messages, temperature=0,
            stop=["Observation:"]
        )
        output = response.choices[0].message.content
        print(output)

        action_match = re.search(r'Action:\s*(\w+)\((.+?)\)', output, re.DOTALL)
        if not action_match:
            return output

        tool_name = action_match.group(1)
        tool_arg = action_match.group(2).strip().strip('"').strip("'")

        if tool_name == "finish":
            print(f"\nFINAL ANSWER: {tool_arg}")
            return tool_arg

        observation = search(tool_arg) if tool_name == "search" else "Unknown tool"
        obs_text = f"Observation: {observation}"
        print(f"{obs_text}\n")

        messages.append({"role": "assistant", "content": output})
        messages.append({"role": "user", "content": obs_text})

run_react("Compare the pricing models of Slack and Microsoft Teams for a 50-person startup")
```

---

## Scenario 2: Plan-and-Execute Blog Writer

**Context:** A content team needs an agent that plans a blog post structure before writing, then executes each section.

**Your Task:**
Build a plan-and-execute agent that:
1. Accepts a blog topic
2. Creates a structured plan (outline with sections)
3. Executes each section by researching and writing
4. Checks if re-planning is needed after each section
5. Assembles the final blog post

**Requirements:**
- Planning phase outputs JSON: `{"sections": [{"title": "...", "research_needed": "..."}]}`
- Execution phase writes each section using an LLM call
- After 2 sections, evaluate if the plan still makes sense (re-plan if needed)
- Final output is a complete blog post in markdown

---

## Solution

```python
import openai
import json
from dotenv import load_dotenv

load_dotenv()
client = openai.OpenAI()

def plan_blog(topic: str) -> list:
    response = client.chat.completions.create(
        model="gpt-4o-mini", temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": """Create a blog post outline. Return JSON:
{"sections": [{"title": "section title", "key_points": ["point1", "point2"], "research_needed": "what to look up"}]}
Include: introduction, 3-4 body sections, conclusion. Total 5-6 sections."""},
            {"role": "user", "content": f"Plan a blog post about: {topic}"}
        ]
    )
    return json.loads(response.choices[0].message.content)["sections"]

def write_section(section: dict, context: str) -> str:
    response = client.chat.completions.create(
        model="gpt-4o-mini", temperature=0.3,
        messages=[
            {"role": "system", "content": "Write a blog section (2-3 paragraphs). Be informative and engaging. Use markdown formatting."},
            {"role": "user", "content": f"Section: {section['title']}\nKey points: {section['key_points']}\n\nPrevious context: {context[:500]}"}
        ]
    )
    return response.choices[0].message.content

def check_plan(sections: list, completed: list, current_idx: int) -> list:
    response = client.chat.completions.create(
        model="gpt-4o-mini", temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": 'Check if remaining sections still make sense. Return: {"replan": false} or {"replan": true, "revised_sections": [...]}'},
            {"role": "user", "content": f"Completed: {json.dumps(completed)}\nRemaining: {json.dumps(sections[current_idx:])}"}
        ]
    )
    result = json.loads(response.choices[0].message.content)
    if result.get("replan"):
        return result["revised_sections"]
    return None

def run_blog_agent(topic: str):
    print(f"Topic: {topic}\n{'='*60}")

    # PLAN
    sections = plan_blog(topic)
    print(f"\n[PLAN] {len(sections)} sections:")
    for s in sections:
        print(f"  - {s['title']}")

    # EXECUTE
    blog_parts = []
    for i, section in enumerate(sections):
        print(f"\n[WRITING] {section['title']}...")
        context = "\n".join(blog_parts[-2:]) if blog_parts else ""
        content = write_section(section, context)
        blog_parts.append(f"## {section['title']}\n\n{content}")

        # Re-plan check after section 2
        if i == 2 and i < len(sections) - 1:
            revised = check_plan(sections, [s["title"] for s in sections[:i+1]], i+1)
            if revised:
                sections = sections[:i+1] + revised
                print(f"[RE-PLAN] Adjusted remaining sections")

    # ASSEMBLE
    blog = f"# {topic}\n\n" + "\n\n".join(blog_parts)
    print(f"\n{'='*60}\nFINAL BLOG POST:\n{'='*60}\n{blog}")
    return blog

run_blog_agent("Why Every Backend Developer Should Learn About AI Agents in 2025")
```

---

## Scenario 3: Self-Correcting Code Generator

**Context:** You need an agent that generates Python functions, tests them, and automatically fixes any issues through reflection.

**Your Task:**
Build a reflection agent that:
1. Generates a Python function based on requirements
2. Runs test cases against it
3. If tests fail, reflects on what went wrong
4. Revises the code and re-tests (max 3 attempts)

**Requirements:**
- Use the Reflexion pattern: accumulate lessons from each failed attempt
- Actually execute the code using `exec()` or `subprocess`
- Track each attempt with its reflection
- Test with: "Write a function `is_palindrome(s)` that checks if a string is a palindrome, ignoring case, spaces, and punctuation"

---

## Solution

```python
import openai
import json
import re
from dotenv import load_dotenv

load_dotenv()
client = openai.OpenAI()

TEST_CASES = [
    {"call": "is_palindrome('racecar')", "expected": True},
    {"call": "is_palindrome('hello')", "expected": False},
    {"call": "is_palindrome('A man a plan a canal Panama')", "expected": True},
    {"call": "is_palindrome('')", "expected": True},
    {"call": "is_palindrome('Was it a car or a cat I saw?')", "expected": True},
]

def extract_code(response: str) -> str:
    match = re.search(r'```python\n(.*?)```', response, re.DOTALL)
    return match.group(1).strip() if match else response.strip()

def test_code(code: str) -> tuple[bool, str]:
    namespace = {}
    try:
        exec(code, namespace)
    except Exception as e:
        return False, f"Syntax/Runtime error: {e}"

    results = []
    all_passed = True
    for test in TEST_CASES:
        try:
            result = eval(test["call"], namespace)
            passed = result == test["expected"]
            status = "PASS" if passed else "FAIL"
            if not passed:
                all_passed = False
            results.append(f"  {status}: {test['call']} = {result} (expected {test['expected']})")
        except Exception as e:
            all_passed = False
            results.append(f"  ERROR: {test['call']} -> {e}")

    return all_passed, "\n".join(results)

def reflexion_agent(task: str, max_attempts: int = 3):
    reflections = []

    for attempt in range(1, max_attempts + 1):
        print(f"\n{'='*50}\nATTEMPT {attempt}\n{'='*50}")

        reflection_ctx = ""
        if reflections:
            reflection_ctx = "\n\nLessons from previous attempts:\n" + "\n".join(
                f"- Attempt {r['attempt']}: {r['lesson']}" for r in reflections
            )

        response = client.chat.completions.create(
            model="gpt-4o-mini", temperature=0.2,
            messages=[
                {"role": "system", "content": f"Write a Python function. Return ONLY the code in a python code block.{reflection_ctx}"},
                {"role": "user", "content": task}
            ]
        )

        code = extract_code(response.choices[0].message.content)
        print(f"Code:\n{code}\n")

        passed, test_output = test_code(code)
        print(f"Tests:\n{test_output}")

        if passed:
            print(f"\nAll tests passed on attempt {attempt}!")
            return code

        # Reflect
        ref_response = client.chat.completions.create(
            model="gpt-4o-mini", temperature=0,
            messages=[
                {"role": "system", "content": "Analyze why the code failed. Provide a concise 1-2 sentence lesson."},
                {"role": "user", "content": f"Code:\n{code}\n\nTest results:\n{test_output}"}
            ]
        )
        lesson = ref_response.choices[0].message.content
        reflections.append({"attempt": attempt, "lesson": lesson})
        print(f"\nReflection: {lesson}")

    return code

reflexion_agent(
    "Write a function `is_palindrome(s)` that checks if a string is a palindrome, "
    "ignoring case, spaces, and punctuation. Return True/False."
)
```

---

## Scenario 4: Parallel Data Pipeline

**Context:** A data team needs to analyze information from 3 independent sources and combine the results into a single report.

**Your Task:**
Build a multi-step tool chain that:
1. Fetches data from 3 sources in parallel (fan-out)
2. Processes each source's data independently
3. Merges all results (fan-in)
4. Generates a final summary report

**Requirements:**
- Use `asyncio.gather()` for parallel execution
- Handle the case where 1 of 3 sources fails (continue with the other 2)
- Track timing for each step
- Print a chain execution summary at the end

---

## Solution

```python
import asyncio
import json
import time
import random

# Simulated data sources
async def fetch_source(name: str) -> dict:
    await asyncio.sleep(random.uniform(0.5, 1.5))  # Simulate network delay
    if name == "source_c" and random.random() < 0.3:
        raise ConnectionError(f"Failed to connect to {name}")
    data = {
        "source_a": {"revenue": 1200000, "users": 50000, "growth": 0.15},
        "source_b": {"revenue": 800000, "users": 30000, "growth": 0.22},
        "source_c": {"revenue": 500000, "users": 15000, "growth": 0.35},
    }
    return data.get(name, {})

async def process_data(name: str, data: dict) -> dict:
    await asyncio.sleep(0.3)
    return {
        "source": name,
        "revenue_per_user": round(data["revenue"] / data["users"], 2),
        "projected_revenue": round(data["revenue"] * (1 + data["growth"]), 2),
        **data
    }

def merge_results(results: list) -> dict:
    total_revenue = sum(r["revenue"] for r in results)
    total_users = sum(r["users"] for r in results)
    avg_growth = sum(r["growth"] for r in results) / len(results)
    return {
        "total_revenue": total_revenue,
        "total_users": total_users,
        "avg_growth": round(avg_growth, 3),
        "sources_included": len(results),
        "details": results,
    }

async def run_pipeline():
    trace = []
    start = time.time()

    # Step 1: Fan-out - fetch all sources in parallel
    print("[Step 1] Fetching data from 3 sources in parallel...")
    fetch_start = time.time()

    tasks = {name: fetch_source(name) for name in ["source_a", "source_b", "source_c"]}
    raw_results = {}

    for name, task in tasks.items():
        try:
            result = await task
            raw_results[name] = result
            trace.append({"step": f"fetch_{name}", "status": "OK", "time": round(time.time() - fetch_start, 2)})
            print(f"  {name}: OK")
        except Exception as e:
            trace.append({"step": f"fetch_{name}", "status": "FAIL", "error": str(e)})
            print(f"  {name}: FAILED ({e})")

    # Step 2: Process each source
    print(f"\n[Step 2] Processing {len(raw_results)} sources...")
    processed = []
    for name, data in raw_results.items():
        result = await process_data(name, data)
        processed.append(result)
        print(f"  Processed {name}: revenue_per_user=${result['revenue_per_user']}")

    # Step 3: Merge results (fan-in)
    print("\n[Step 3] Merging results...")
    merged = merge_results(processed)

    # Step 4: Generate summary
    print("\n[Step 4] Summary Report")
    print(f"  Total Revenue: ${merged['total_revenue']:,.0f}")
    print(f"  Total Users: {merged['total_users']:,}")
    print(f"  Avg Growth: {merged['avg_growth']:.1%}")
    print(f"  Sources: {merged['sources_included']}/3")

    total_time = time.time() - start
    print(f"\n[Pipeline Complete] {total_time:.2f}s | Steps: {len(trace)}")
    for t in trace:
        print(f"  {t['step']}: {t['status']} ({t.get('time', 'N/A')}s)")

asyncio.run(run_pipeline())
```
