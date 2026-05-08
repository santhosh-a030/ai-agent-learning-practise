# Quiz: AI Agentic Development -- Phase 2 (Core Agent Patterns)

## Q1: What does ReAct stand for, and what are its three steps?

**ReAct** stands for **Reasoning + Acting**. The three steps are:

1. **Thought**: The LLM explicitly writes its reasoning about what to do next
2. **Action**: The LLM chooses and calls a tool with specific arguments
3. **Observation**: The tool result is fed back to the LLM

These repeat in a loop until the agent decides it has enough information and calls a `finish()` action.

The key insight: making the LLM "think out loud" before each action improves its decision-making and makes behavior debuggable.

---

## Q2: What's the difference between prompt-based ReAct and native tool calling ReAct?

**Prompt-based ReAct** (classic):
- Uses the system prompt to enforce `Thought: / Action: / Observation:` text format
- You parse the LLM's text output to extract the action
- Uses `stop=["Observation:"]` to pause before observations
- More fragile (regex parsing), works with any LLM

**Native tool calling ReAct** (modern):
- Uses the LLM's built-in function calling for actions
- Reasoning appears in the `content` field, tool calls in `tool_calls`
- More robust, structured, and reliable
- Requires a model that supports function calling

Modern approach is preferred. Use prompt-based only when the LLM doesn't support native tool calling.

---

## Q3: What is the Plan-and-Execute pattern? How does it differ from ReAct?

**Plan-and-Execute**: The agent creates a complete plan upfront, then executes each step:
1. **Plan**: Decompose the task into ordered steps with dependencies
2. **Execute**: Run each step sequentially (or in parallel if independent)
3. **Re-plan**: Optionally revise the plan if intermediate results change things

**vs ReAct**:
- ReAct is **reactive** -- decides one step at a time based on latest observation
- Plan-and-Execute is **proactive** -- thinks through the whole task before starting
- ReAct is better for simple, linear tasks; Plan-and-Execute is better for complex, multi-step tasks
- Plan-and-Execute has higher upfront cost (planning step uses tokens) but more directed execution

---

## Q4: What are the three types of task decomposition?

1. **Sequential**: Steps depend on each other, must run in order
   - Step 1 → Step 2 → Step 3

2. **Parallel**: Steps are independent, can run simultaneously
   - Step 1a, 1b, 1c (all at once) → Step 2 (combines results)

3. **Hierarchical**: Steps contain sub-steps (nested decomposition)
   - Step 1 → Sub-step 1.1, 1.2, 1.3 → Step 2

Real tasks often combine all three. For example: plan sequentially, research in parallel, write hierarchically.

---

## Q5: What is the Reflection pattern? When should you use it?

The Reflection pattern has the agent evaluate and improve its own output:

```
Generate → Critique → Revise → Check quality → Done (or loop)
```

**Use when:**
- Output quality matters more than speed (code generation, writing, analysis)
- The first attempt is often not good enough
- There are clear quality criteria to evaluate against

**Don't use when:**
- The task has a clear correct answer (simple factual queries)
- Latency is critical
- The first response is usually sufficient

---

## Q6: What is Reflexion and how does it differ from basic Reflection?

**Basic Reflection**: Generate → Critique → Revise → Done. Each iteration starts fresh with just the critique.

**Reflexion**: Accumulates **lessons learned** across failed attempts:
- Attempt 1: Fails → Reflect: "I forgot to handle edge case X"
- Attempt 2: Fails → Reflect: "I handled X but missed Y" (knows about X from attempt 1)
- Attempt 3: Success (learned from BOTH reflections)

The key difference: Reflexion **builds a memory of past mistakes** and injects them into future attempts. It's like a developer learning from their own debugging history within a session.

---

## Q7: What's wrong with this agent flow? How would you fix it?

```
User: "Analyze sales data and create a chart"
Agent: search("sales data") → search("sales data") → search("sales data") → [max steps]
```

This is an **infinite loop** -- the agent keeps calling the same tool without making progress. Common causes:

1. **Tool returns unhelpful results** but the agent doesn't realize it
2. **No stopping condition** in the system prompt
3. **No variety in approach** -- the agent doesn't try different queries

**Fixes:**
- Set `max_steps` (already done, but too high)
- Add to system prompt: "If a tool returns unhelpful results, try a different query or tool"
- Track previous tool calls and prevent exact duplicates
- After 2 failed attempts with the same tool, force the agent to move on or ask the user
- Add a `thought` step so the agent reasons about why the search isn't working

---

## Q8: What are the 5 multi-step tool chain patterns?

1. **Sequential Chain**: Tool A → Tool B → Tool C (each output feeds the next)
2. **Parallel Fan-Out/Fan-In**: Run A, B, C simultaneously → Merge results
3. **Conditional Branching**: Based on result, take Path A or Path B
4. **Loop with Condition**: Repeat until quality threshold is met
5. **Map-Reduce**: Split input into chunks → Process each → Combine results

These can be combined. For example: fan-out search → sequential processing → conditional quality check → loop if not good enough.

---

## Q9: How do you handle errors in a multi-step tool chain?

Four strategies:

| Strategy | When to Use |
|----------|-------------|
| **Retry** | Transient failures (network timeouts) |
| **Fallback** | Primary tool unavailable, use alternative |
| **Skip** | Non-critical step, continue with partial data |
| **Re-plan** | Fundamental failure, need a new approach |

Implementation:
```python
try:
    result = tool(args)
except TransientError:
    result = tool(args)  # Retry
except ToolUnavailable:
    result = fallback_tool(args)  # Fallback
except NonCriticalError:
    result = None  # Skip
except FatalError:
    result = replan(task, error)  # Re-plan
```

For multi-step chains, use `return_exceptions=True` with `asyncio.gather()` so one failure doesn't kill the entire chain.

---

## Q10: What is Tree-of-Thought (ToT) and when is it useful?

Tree-of-Thought explores **multiple reasoning paths** before committing to one:

```
            [Problem]
           /    |    \
      [Plan A] [Plan B] [Plan C]
          ↓        ↓        ↓
      [Eval: 6]  [Eval: 9] [Eval: 4]
                    ↓
              [Execute Plan B]
```

**How it works:**
1. Generate 3+ candidate approaches
2. Evaluate each (score or rank)
3. Select the best one
4. Execute it

**Useful when:**
- The problem has multiple valid approaches
- The cost of choosing wrong is high
- You have token budget for exploring alternatives
- Complex reasoning tasks (math, strategy, architecture decisions)

**Not useful when:**
- There's an obvious single approach
- Latency matters (3x LLM calls for evaluation)
- The task is simple enough that the first approach usually works

---

## Q11: What is the difference between agent-managed and code-managed tool chains?

**Agent-managed**: The LLM decides the entire chain at runtime:
- Agent sees tools, decides which to call and in what order
- Flexible -- adapts to unexpected results
- Less predictable, higher token cost
- Example: ReAct agent with multiple tools

**Code-managed**: You define the chain in code, LLM fills in details:
- Chain structure is hardcoded: `search → extract → analyze → report`
- Predictable, efficient, easier to test
- Less flexible -- can't adapt if a step fails unexpectedly
- Example: Fixed pipeline with LLM calls at each step

**Hybrid**: Code defines the structure, LLM handles branching decisions:
- Best of both: predictable flow with intelligent routing
- More complex to implement
- Example: Fixed pipeline with conditional edges based on LLM classification

---

## Q12: Design a reflection loop for a code review agent. What evaluation criteria would you use?

For a code review reflection agent, evaluate on 5 dimensions:

```python
evaluation_criteria = {
    "correctness": "Does the code produce expected output for all test cases? Score 1-10",
    "edge_cases": "Does it handle empty inputs, nulls, large inputs, boundary conditions? Score 1-10",
    "readability": "Is the code clean, well-named, and easy to understand? Score 1-10",
    "efficiency": "Is the algorithm efficient? No unnecessary loops or operations? Score 1-10",
    "security": "No injection vulnerabilities, no eval(), no hardcoded secrets? Score 1-10"
}
```

The loop: Generate code → Score all 5 criteria → If any < 7, revise with specific feedback → Re-score → Stop when all >= 8 or max 3 iterations.

Use a **separate critic** (different system prompt) rather than self-critique for better results.
