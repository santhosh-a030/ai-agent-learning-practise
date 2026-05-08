# 02: Planning Agents

## Overview

Planning agents create a structured plan before executing any actions. Instead of reasoning one step at a time (like ReAct), they decompose a complex task into a sequence of subtasks, then execute each one. This "plan first, execute second" approach is more effective for complex tasks that benefit from upfront strategy. Planning agents can also revise their plans mid-execution when they encounter unexpected results.

## Key Concepts

- **Plan-and-Execute**: Create a full plan upfront, then execute steps sequentially
- **Task Decomposition**: Breaking a complex task into smaller, manageable subtasks
- **Dynamic Re-planning**: Updating the plan based on intermediate results
- **Tree-of-Thought**: Exploring multiple reasoning paths and selecting the best one
- **Hierarchical Planning**: Plans that contain sub-plans (nested decomposition)
- **Plan Validation**: Checking if a plan is feasible before execution

## Explanation

### Plan-and-Execute Pattern

```
┌──────────────────────────────────────────────┐
│              PLAN-AND-EXECUTE                 │
│                                               │
│  1. PLAN: Break task into steps               │
│     [Step 1] → [Step 2] → [Step 3] → [Done]  │
│                                               │
│  2. EXECUTE: Run each step                    │
│     Step 1: ✓ (result: ...)                   │
│     Step 2: ✓ (result: ...)                   │
│     Step 3: ✗ (error! → RE-PLAN)              │
│                                               │
│  3. RE-PLAN (if needed):                      │
│     [Step 3a] → [Step 3b] → [Done]           │
└──────────────────────────────────────────────┘
```

### Plan-and-Execute vs ReAct

| Aspect | ReAct | Plan-and-Execute |
|--------|-------|-----------------|
| Strategy | Step-by-step reactive | Upfront planning |
| Best for | Simple, linear tasks | Complex, multi-step tasks |
| Error handling | React to errors as they come | Re-plan when steps fail |
| Efficiency | May wander or backtrack | More directed execution |
| Overhead | Low (just thinks one step ahead) | Higher (planning step costs tokens) |

### Task Decomposition Strategies

**1. Sequential Decomposition**: Steps depend on each other
```
Task: "Create a market analysis report"
Plan:
  1. Search for market size data
  2. Find top competitors
  3. Analyze pricing trends
  4. Write executive summary
  5. Compile final report
```

**2. Parallel Decomposition**: Independent steps can run simultaneously
```
Task: "Compare three cloud providers"
Plan:
  1a. Research AWS pricing    │
  1b. Research GCP pricing    │ (parallel)
  1c. Research Azure pricing  │
  2.  Compare and summarize   (depends on 1a, 1b, 1c)
```

**3. Hierarchical Decomposition**: Steps have sub-steps
```
Task: "Build a web application"
Plan:
  1. Set up backend
     1.1 Design database schema
     1.2 Create API endpoints
     1.3 Add authentication
  2. Build frontend
     2.1 Create component structure
     2.2 Implement pages
     2.3 Connect to API
  3. Deploy
```

### Tree-of-Thought (ToT)

For complex reasoning, explore multiple approaches and pick the best:

```
                    [Problem]
                   /    |    \
              [Path A] [Path B] [Path C]
              /    \      |       \
         [A1]  [A2]  [B1]     [C1]
                 ↓
            [Best Path: A2]
```

The agent generates multiple candidate plans, evaluates each, and selects the most promising one.

## Example

```python
import openai
import json
from dotenv import load_dotenv
from typing import Optional

load_dotenv()

client = openai.OpenAI()

# ============================================================
# Plan-and-Execute Agent
# ============================================================

def create_plan(task: str) -> list:
    """Use the LLM to decompose a task into a plan."""
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": """You are a planning agent. Given a task, create a detailed execution plan.

Return JSON in this exact format:
{
    "task": "the original task",
    "plan": [
        {"step": 1, "action": "tool_name", "input": "description of what to do", "depends_on": []},
        {"step": 2, "action": "tool_name", "input": "description", "depends_on": [1]},
        ...
    ],
    "expected_outcome": "what the final result should look like"
}

Available actions/tools:
- search: Search for information on a topic
- analyze: Analyze data or text to extract insights
- calculate: Perform calculations
- summarize: Summarize gathered information
- compose: Write a final response or report

Each step should be small and specific. Include dependencies (which steps must complete first)."""},
            {"role": "user", "content": f"Create a plan for: {task}"}
        ]
    )
    plan = json.loads(response.choices[0].message.content)
    return plan

def execute_step(step: dict, context: dict) -> str:
    """Execute a single step of the plan using the LLM."""
    # Build context from completed steps
    context_text = "\n".join([
        f"Step {k}: {v}" for k, v in context.items()
    ]) if context else "No previous context."

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0,
        messages=[
            {"role": "system", "content": f"""You are executing step {step['step']} of a plan.
Action type: {step['action']}
Your task: {step['input']}

Previous results:
{context_text}

Execute this step and return a clear, concise result. If this is a 'search' action, provide realistic information. If 'analyze', provide analysis. If 'compose', write the content."""},
            {"role": "user", "content": f"Execute: {step['input']}"}
        ]
    )
    return response.choices[0].message.content

def should_replan(step: dict, result: str, original_plan: dict) -> Optional[list]:
    """Check if we need to re-plan based on a step's result."""
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": """Evaluate whether the plan needs to be revised based on the latest result.

Return JSON:
{
    "needs_replan": true/false,
    "reason": "why re-planning is needed (or not)",
    "revised_remaining_steps": [...]  // only if needs_replan is true
}"""},
            {"role": "user", "content": f"""Original plan: {json.dumps(original_plan)}
Just completed step {step['step']}: {step['input']}
Result: {result}

Does the remaining plan still make sense, or do we need to adjust?"""}
        ]
    )
    evaluation = json.loads(response.choices[0].message.content)
    if evaluation.get("needs_replan"):
        return evaluation.get("revised_remaining_steps")
    return None

def run_planning_agent(task: str):
    """Run the full plan-and-execute agent."""
    print(f"Task: {task}")
    print("=" * 60)

    # Phase 1: Create the plan
    print("\n[PLANNING PHASE]")
    plan = create_plan(task)

    print(f"Expected outcome: {plan['expected_outcome']}")
    print(f"\nPlan ({len(plan['plan'])} steps):")
    for step in plan["plan"]:
        deps = f" (depends on: {step['depends_on']})" if step["depends_on"] else ""
        print(f"  Step {step['step']}: [{step['action']}] {step['input']}{deps}")

    # Phase 2: Execute the plan
    print("\n[EXECUTION PHASE]")
    context = {}  # Store results from completed steps

    steps = plan["plan"]
    step_idx = 0

    while step_idx < len(steps):
        step = steps[step_idx]

        # Check dependencies are met
        deps_met = all(d in context for d in step.get("depends_on", []))
        if not deps_met:
            print(f"  Step {step['step']}: Waiting for dependencies {step['depends_on']}")
            step_idx += 1
            continue

        print(f"\n  Executing Step {step['step']}: [{step['action']}] {step['input']}")

        result = execute_step(step, context)
        context[step["step"]] = result

        print(f"  Result: {result[:200]}{'...' if len(result) > 200 else ''}")

        # Check if re-planning is needed (every 2 steps to save API calls)
        if step_idx > 0 and step_idx % 2 == 0 and step_idx < len(steps) - 1:
            revised = should_replan(step, result, plan)
            if revised:
                print(f"\n  [RE-PLANNING] Adjusting remaining steps...")
                remaining_steps = revised
                steps = steps[:step_idx + 1] + remaining_steps
                print(f"  New plan has {len(steps)} total steps")

        step_idx += 1

    # Phase 3: Return final result
    print("\n[COMPLETE]")
    last_result = context[max(context.keys())]
    print(f"\nFinal Result:\n{last_result}")
    return last_result


if __name__ == "__main__":
    run_planning_agent(
        "Research and compare Python web frameworks (Django, FastAPI, Flask) "
        "for building a REST API. Consider performance, ease of use, and ecosystem. "
        "Provide a recommendation for a startup building a new product."
    )
```

## Exercise

### Build a Research Planning Agent

Create a planning agent that can research any topic and produce a structured report:

1. **Planning Phase:**
   - Accept a research question from the user
   - Generate a plan with 5-8 steps
   - Identify which steps can run in parallel
   - Display the plan for user review

2. **Execution Phase:**
   - Execute each step, respecting dependencies
   - After step 3, evaluate if re-planning is needed
   - Store intermediate results

3. **Report Phase:**
   - Compile all findings into a structured markdown report
   - Include sources/reasoning for each section

4. **Test with:**
   - "Compare serverless vs containers for a microservices architecture"
   - "What are the pros and cons of GraphQL vs REST for mobile apps?"

5. **Bonus: Add Tree-of-Thought**
   - For the planning phase, generate 3 different plans
   - Score each plan on completeness and efficiency
   - Select and execute the best one

<details>
<summary>Hint</summary>
Structure your plan steps with clear dependency tracking. Use a dictionary to store results keyed by step number. For parallel execution, identify steps with no dependencies on each other and use `asyncio.gather()`. For Tree-of-Thought, generate three plans with different system prompts (e.g., "plan as a thorough researcher", "plan for efficiency", "plan for breadth") and have the LLM score them.
</details>

## What's Next

Planning helps with complex tasks, but what about improving outputs after they're generated? The next topic covers Reflection and Self-Correction -- agents that evaluate and improve their own work.
