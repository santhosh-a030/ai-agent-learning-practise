# 03: Reflection & Self-Correction

## Overview

Reflection is the ability of an agent to evaluate its own outputs and improve them. Instead of returning the first answer it generates, a reflective agent critiques its work, identifies weaknesses, and iterates until the output meets quality standards. This pattern dramatically improves output quality for tasks like writing, coding, analysis, and decision-making.

## Key Concepts

- **Self-Reflection**: Agent evaluates its own output against criteria
- **Critique-Revise Loop**: Generate -> Critique -> Revise -> Repeat
- **Evaluation Criteria**: Specific dimensions to evaluate (accuracy, completeness, clarity)
- **Reflexion**: A variant where the agent learns from past mistakes within a session
- **Multi-Perspective Review**: Using different "reviewer" personas to catch different issues
- **Convergence**: Knowing when the output is good enough to stop iterating

## Explanation

### The Reflection Loop

```
┌─────────────────────────────────────────────┐
│           REFLECTION PATTERN                 │
│                                              │
│  1. GENERATE: Create initial output          │
│         ↓                                    │
│  2. REFLECT: Evaluate the output             │
│     - What's good?                           │
│     - What's missing?                        │
│     - What's wrong?                          │
│     - Score: X/10                            │
│         ↓                                    │
│  3. DECIDE: Good enough?                     │
│     - YES → Return output                   │
│     - NO  → Revise and go to step 2         │
└─────────────────────────────────────────────┘
```

### Types of Reflection

**1. Self-Critique**: Same LLM evaluates its own work
```
Generate → Self-Critique → Revise → Done
```
Simple but limited -- the same blind spots may persist.

**2. Separate Critic**: Use a different prompt/persona to critique
```
Generator LLM → Critic LLM → Revised by Generator → Done
```
More robust because the critic has a different perspective.

**3. Multi-Reviewer**: Multiple critics with different focuses
```
Generator → Code Review Critic    ──┐
           → Security Critic       ──┤→ Aggregate → Revise
           → Performance Critic    ──┘
```

**4. Reflexion (Learning from History)**
```
Attempt 1: Failed (reflection: "I forgot to handle edge case X")
Attempt 2: Failed (reflection: "I handled X but missed Y")
Attempt 3: Success (learned from both reflections)
```
The agent accumulates reflections to avoid repeating mistakes.

### When to Use Reflection

| Good For | Not Ideal For |
|----------|---------------|
| Code generation | Simple factual queries |
| Writing/content | Time-critical tasks |
| Analysis/reports | Tasks with clear right/wrong answers |
| Complex reasoning | When first attempt is usually correct |
| Creative tasks | When latency matters more than quality |

### Evaluation Criteria Design

Good reflection needs specific criteria. Vague criteria like "is it good?" produce vague reflections.

```python
evaluation_criteria = {
    "correctness": "Does the code produce the expected output for all test cases?",
    "edge_cases": "Does it handle empty input, null values, and boundary conditions?",
    "readability": "Is the code clean, well-named, and easy to understand?",
    "efficiency": "Is the algorithm efficient? Are there unnecessary operations?",
    "security": "Are there any security vulnerabilities (injection, etc.)?",
}
```

## Example

```python
import openai
import json
from dotenv import load_dotenv

load_dotenv()

client = openai.OpenAI()


# ============================================================
# Pattern 1: Basic Reflection (Generate → Critique → Revise)
# ============================================================

def generate_code(task: str) -> str:
    """Generate initial code for a task."""
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0.3,
        messages=[
            {"role": "system", "content": "You are an expert Python developer. Write clean, working code. Return ONLY the code, no explanations."},
            {"role": "user", "content": task}
        ]
    )
    return response.choices[0].message.content

def critique_code(code: str, task: str) -> dict:
    """Critique generated code on multiple dimensions."""
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": """You are a senior code reviewer. Evaluate the code on these criteria:

1. Correctness: Does it solve the task correctly?
2. Edge Cases: Does it handle edge cases?
3. Readability: Is it clean and well-structured?
4. Efficiency: Is it performant?
5. Best Practices: Does it follow Python best practices?

Return JSON:
{
    "scores": {"correctness": 1-10, "edge_cases": 1-10, "readability": 1-10, "efficiency": 1-10, "best_practices": 1-10},
    "overall_score": 1-10,
    "issues": ["issue 1", "issue 2", ...],
    "suggestions": ["suggestion 1", "suggestion 2", ...],
    "is_acceptable": true/false  (true if overall_score >= 8)
}"""},
            {"role": "user", "content": f"Task: {task}\n\nCode to review:\n```python\n{code}\n```"}
        ]
    )
    return json.loads(response.choices[0].message.content)

def revise_code(code: str, task: str, critique: dict) -> str:
    """Revise code based on critique."""
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        temperature=0.2,
        messages=[
            {"role": "system", "content": "You are an expert Python developer. Revise the code based on the feedback. Return ONLY the improved code, no explanations."},
            {"role": "user", "content": f"""Task: {task}

Current code:
```python
{code}
```

Critique:
- Issues: {json.dumps(critique['issues'])}
- Suggestions: {json.dumps(critique['suggestions'])}
- Scores: {json.dumps(critique['scores'])}

Fix ALL issues and implement ALL suggestions. Return the complete revised code."""}
        ]
    )
    return response.choices[0].message.content

def reflection_agent(task: str, max_iterations: int = 3) -> str:
    """Run the full reflection loop."""
    print(f"Task: {task}")
    print("=" * 60)

    # Step 1: Generate initial code
    print("\n[Iteration 1: GENERATE]")
    code = generate_code(task)
    print(f"Generated initial code ({len(code)} chars)")

    for iteration in range(max_iterations):
        # Step 2: Critique
        print(f"\n[Iteration {iteration + 1}: CRITIQUE]")
        critique = critique_code(code, task)

        print(f"Overall Score: {critique['overall_score']}/10")
        print(f"Scores: {json.dumps(critique['scores'])}")
        if critique['issues']:
            print(f"Issues: {critique['issues']}")

        # Step 3: Check if good enough
        if critique.get('is_acceptable', False) or critique['overall_score'] >= 8:
            print(f"\n[ACCEPTED after {iteration + 1} iteration(s)]")
            print(f"\nFinal Code:\n{code}")
            return code

        # Step 4: Revise
        print(f"\n[Iteration {iteration + 1}: REVISE]")
        code = revise_code(code, task, critique)
        print(f"Revised code ({len(code)} chars)")

    print(f"\n[MAX ITERATIONS REACHED]")
    print(f"\nFinal Code:\n{code}")
    return code


# ============================================================
# Pattern 2: Reflexion (Learning from Past Attempts)
# ============================================================

def reflexion_agent(task: str, test_cases: list, max_attempts: int = 3) -> str:
    """Agent that learns from past failures to improve."""
    reflections = []  # Accumulated lessons from failures

    for attempt in range(1, max_attempts + 1):
        print(f"\n{'='*60}")
        print(f"ATTEMPT {attempt}")
        print(f"{'='*60}")

        # Include past reflections in the prompt
        reflection_text = ""
        if reflections:
            reflection_text = "\n\nLessons from previous attempts:\n" + "\n".join(
                f"- Attempt {r['attempt']}: {r['lesson']}" for r in reflections
            )

        # Generate code with accumulated knowledge
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            temperature=0.2,
            messages=[
                {"role": "system", "content": f"""You are an expert Python developer.
Write a function that solves the given task. Return ONLY the code.
{reflection_text}"""},
                {"role": "user", "content": task}
            ]
        )
        code = response.choices[0].message.content
        print(f"Generated code:\n{code}\n")

        # Test the code
        all_passed = True
        for i, test in enumerate(test_cases):
            try:
                # Create a namespace and execute the code + test
                namespace = {}
                exec(code.replace("```python", "").replace("```", ""), namespace)

                # Run the test
                result = eval(test["call"], namespace)
                expected = test["expected"]

                if result == expected:
                    print(f"  Test {i+1}: PASS ({test['call']} == {expected})")
                else:
                    print(f"  Test {i+1}: FAIL ({test['call']} returned {result}, expected {expected})")
                    all_passed = False
            except Exception as e:
                print(f"  Test {i+1}: ERROR ({e})")
                all_passed = False

        if all_passed:
            print(f"\nAll tests passed on attempt {attempt}!")
            return code

        # Reflect on failure
        reflection_response = client.chat.completions.create(
            model="gpt-4o-mini",
            temperature=0,
            messages=[
                {"role": "system", "content": "You are debugging code. Analyze why the code failed and provide a concise lesson learned (1-2 sentences)."},
                {"role": "user", "content": f"Task: {task}\nCode:\n{code}\nTest results above show failures. What went wrong and how to fix it?"}
            ]
        )
        lesson = reflection_response.choices[0].message.content
        reflections.append({"attempt": attempt, "lesson": lesson})
        print(f"\nReflection: {lesson}")

    print("\nMax attempts reached.")
    return code


if __name__ == "__main__":
    # Test Pattern 1: Basic Reflection
    print("PATTERN 1: BASIC REFLECTION")
    print("=" * 60)
    reflection_agent(
        "Write a Python function `merge_sorted_lists(list1, list2)` that merges two sorted lists "
        "into a single sorted list. Handle edge cases: empty lists, lists of different lengths, "
        "duplicate values. Do not use the built-in sorted() function."
    )

    # Test Pattern 2: Reflexion
    print("\n\nPATTERN 2: REFLEXION")
    print("=" * 60)
    reflexion_agent(
        "Write a function `flatten(nested)` that flattens a deeply nested list. "
        "Example: flatten([1, [2, [3, 4], 5], 6]) should return [1, 2, 3, 4, 5, 6]",
        test_cases=[
            {"call": "flatten([1, [2, [3, 4], 5], 6])", "expected": [1, 2, 3, 4, 5, 6]},
            {"call": "flatten([])", "expected": []},
            {"call": "flatten([1, 2, 3])", "expected": [1, 2, 3]},
            {"call": "flatten([[[[1]]]])", "expected": [1]},
            {"call": "flatten([1, [2], [[3]], [[[4]]]])", "expected": [1, 2, 3, 4]},
        ]
    )
```

## Exercise

### Build a Writing Reflection Agent

Create an agent that writes and iteratively improves technical blog posts:

1. **Generate**: Write an initial draft based on a topic
2. **Multi-Critic Review**: Evaluate the draft from three perspectives:
   - **Technical Accuracy Critic**: Is the content correct and precise?
   - **Readability Critic**: Is it clear and well-structured for the target audience?
   - **Engagement Critic**: Is it interesting? Does it have good examples?
3. **Aggregate Feedback**: Combine all critiques into a single improvement plan
4. **Revise**: Improve the draft addressing all feedback
5. **Repeat** until all three critics score >= 8/10 or max 3 iterations

**Test with:** "Write a technical blog post explaining how database indexing works, targeted at junior developers"

**Requirements:**
- Each critic should return a score (1-10) and specific feedback
- Print the scores at each iteration to show improvement
- Save each draft version so you can compare them

<details>
<summary>Hint</summary>
Create three separate critique functions, each with a different system prompt focused on their specialty. Use structured output (JSON) for each critic so you can easily aggregate scores. The revision prompt should include ALL three critiques. Track convergence by comparing scores across iterations.
</details>

## What's Next

Now that you can build agents that plan and improve their outputs, the next topic covers Multi-Step Tool Chains -- orchestrating complex sequences of tool calls where outputs from one tool feed into the next.
