# 01: ReAct Pattern

## Overview

ReAct (Reasoning + Acting) is the most fundamental and widely-used agent pattern. It interleaves reasoning (thinking about what to do) with acting (executing tools) in a loop. The LLM explicitly writes out its thought process before each action, making the agent's behavior transparent and debuggable. If you learn only one agent pattern, make it this one.

## Key Concepts

- **Thought-Action-Observation Loop**: The three-step cycle that drives ReAct agents
- **Explicit Reasoning**: The LLM writes its reasoning before each action (chain-of-thought)
- **Observation Grounding**: Tool results ground the agent in reality, preventing hallucination
- **Stopping Condition**: How the agent knows when to stop the loop and return an answer
- **Trace/Trajectory**: The full sequence of thoughts, actions, and observations

## Explanation

### The ReAct Loop

```
User Task: "What is the population of the capital of France?"

Thought 1: I need to find the capital of France first, then look up its population.
Action 1:  search("capital of France")
Observation 1: The capital of France is Paris.

Thought 2: Now I know the capital is Paris. I need to find its population.
Action 2:  search("population of Paris")
Observation 2: The population of Paris is approximately 2.1 million (city proper).

Thought 3: I have all the information I need to answer the question.
Action 3:  finish("The population of the capital of France (Paris) is approximately 2.1 million.")
```

Each cycle has three parts:
1. **Thought**: The LLM reasons about the current state and what to do next
2. **Action**: The LLM chooses a tool and provides arguments
3. **Observation**: The tool result is fed back to the LLM

### Why ReAct Works

The key insight is that **thinking out loud improves decision-making**. When the LLM writes its reasoning:
- It's less likely to hallucinate (grounded by observations)
- It can decompose complex tasks into steps
- It can recover from errors by reasoning about what went wrong
- Developers can debug by reading the trace

### ReAct vs Plain Tool Calling

| Aspect | Plain Tool Calling | ReAct |
|--------|-------------------|-------|
| Reasoning | Implicit (hidden in model weights) | Explicit (written as "Thought") |
| Debuggability | Hard to understand why a tool was called | Clear reasoning at each step |
| Error Recovery | Limited | Can reason about errors and adapt |
| Token Cost | Lower (no explicit thoughts) | Higher (extra tokens for reasoning) |

### Implementation Approaches

**Approach 1: Prompt-Based ReAct** (original paper style)
- Use the system prompt to enforce Thought/Action/Observation format
- Parse the LLM's text output to extract actions
- More fragile but works with any LLM

**Approach 2: Native Tool Calling + Reasoning** (modern approach)
- Use the LLM's built-in function calling for actions
- Add a "thinking" field or let the LLM include reasoning in its content
- More robust and easier to implement

### Common Pitfalls

1. **Infinite Loops**: Agent keeps calling tools without making progress. Always set a max_steps limit.
2. **Premature Stopping**: Agent returns an answer before gathering enough information. Improve the system prompt.
3. **Observation Overload**: Tool returns too much data, eating up the context window. Truncate or summarize tool results.
4. **Thought Drift**: Agent's reasoning becomes disconnected from the task. Re-anchor with the original goal.

## Example

```python
import openai
import json
import re
from dotenv import load_dotenv

load_dotenv()

client = openai.OpenAI()

# ============================================================
# Approach 1: Prompt-Based ReAct (Classic Style)
# ============================================================

REACT_SYSTEM_PROMPT = """You are a research assistant that answers questions by searching for information.

You have access to these tools:
- search(query): Search for information on a topic. Returns relevant text.
- calculate(expression): Evaluate a mathematical expression. Returns the result.
- finish(answer): Return the final answer to the user.

You MUST follow this exact format for every step:

Thought: <your reasoning about what to do next>
Action: <tool_name>(<arguments>)

Wait for the Observation before continuing. After receiving an observation, continue with another Thought/Action pair.

When you have enough information to answer, use:
Thought: I now have enough information to answer.
Action: finish(<your final answer>)

IMPORTANT: Always start with a Thought. Never skip the Thought step."""

# Simulated tools
def search(query: str) -> str:
    knowledge = {
        "capital of France": "The capital of France is Paris. Paris is the largest city in France.",
        "population of Paris": "The population of Paris is approximately 2.16 million in the city proper and 12.4 million in the metropolitan area (2023).",
        "area of Paris": "Paris covers an area of 105.4 square kilometers (40.7 square miles).",
        "Eiffel Tower height": "The Eiffel Tower is 330 meters (1,083 feet) tall including antennas.",
        "GDP of France": "The GDP of France is approximately $3.05 trillion USD (2023), making it the 7th largest economy.",
    }
    for key, value in knowledge.items():
        if key.lower() in query.lower() or any(word in query.lower() for word in key.lower().split()):
            return value
    return f"No results found for: {query}"

def calculate(expression: str) -> str:
    try:
        # Safety: only allow basic math operations
        allowed_chars = set("0123456789+-*/()._ ")
        if not all(c in allowed_chars for c in expression):
            return "Error: Only basic math operations are allowed"
        result = eval(expression)
        return str(result)
    except Exception as e:
        return f"Error: {str(e)}"

def execute_action(action_str: str) -> str:
    """Parse and execute an action string like 'search(query)' or 'calculate(1+1)'."""
    match = re.match(r'(\w+)\((.+)\)', action_str.strip())
    if not match:
        return f"Error: Could not parse action: {action_str}"

    tool_name = match.group(1)
    args = match.group(2).strip().strip('"').strip("'")

    if tool_name == "search":
        return search(args)
    elif tool_name == "calculate":
        return calculate(args)
    elif tool_name == "finish":
        return f"FINAL_ANSWER: {args}"
    else:
        return f"Error: Unknown tool: {tool_name}"

def run_react_agent(question: str, max_steps: int = 7):
    """Run a ReAct agent using prompt-based approach."""
    messages = [
        {"role": "system", "content": REACT_SYSTEM_PROMPT},
        {"role": "user", "content": question}
    ]

    print(f"Question: {question}\n")

    for step in range(max_steps):
        # Get the LLM's next thought + action
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages,
            temperature=0,
            stop=["Observation:"],  # Stop before observation so we can inject real results
        )

        llm_output = response.choices[0].message.content
        print(llm_output)

        # Extract the action
        action_match = re.search(r'Action:\s*(.+)', llm_output)
        if not action_match:
            print("[Agent stopped without an action]")
            return llm_output

        action = action_match.group(1).strip()

        # Execute the action
        observation = execute_action(action)

        # Check if this is the final answer
        if observation.startswith("FINAL_ANSWER:"):
            final = observation.replace("FINAL_ANSWER: ", "")
            print(f"\n{'='*50}")
            print(f"FINAL ANSWER: {final}")
            return final

        # Feed observation back
        observation_text = f"Observation: {observation}"
        print(observation_text)
        print()

        messages.append({"role": "assistant", "content": llm_output})
        messages.append({"role": "user", "content": observation_text})

    return "Agent reached maximum steps without finishing."


# ============================================================
# Approach 2: Modern ReAct with Native Tool Calling
# ============================================================

def run_modern_react_agent(question: str, max_steps: int = 7):
    """ReAct agent using native function calling (modern approach)."""

    tools = [
        {
            "type": "function",
            "function": {
                "name": "search",
                "description": "Search for information. Use this to find facts, data, or explanations.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {"type": "string", "description": "What to search for"}
                    },
                    "required": ["query"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "calculate",
                "description": "Evaluate a math expression. Use for any calculations.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "expression": {"type": "string", "description": "Math expression to evaluate"}
                    },
                    "required": ["expression"]
                }
            }
        }
    ]

    messages = [
        {"role": "system", "content": """You are a research assistant. Think step by step.
Before each action, explain your reasoning in your response text.
Use tools to gather information, then provide a complete answer."""},
        {"role": "user", "content": question}
    ]

    print(f"Question: {question}\n")

    for step in range(max_steps):
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages,
            tools=tools,
            temperature=0,
        )

        message = response.choices[0].message

        # Print the reasoning (if any)
        if message.content:
            print(f"Thought: {message.content}")

        if not message.tool_calls:
            print(f"\nFINAL ANSWER: {message.content}")
            return message.content

        messages.append(message)

        for tool_call in message.tool_calls:
            func_name = tool_call.function.name
            func_args = json.loads(tool_call.function.arguments)

            print(f"Action: {func_name}({func_args})")

            if func_name == "search":
                result = search(func_args["query"])
            elif func_name == "calculate":
                result = calculate(func_args["expression"])
            else:
                result = "Unknown tool"

            print(f"Observation: {result}\n")

            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": result
            })

    return "Max steps reached."


if __name__ == "__main__":
    print("=" * 60)
    print("CLASSIC REACT (Prompt-based)")
    print("=" * 60)
    run_react_agent("What is the population density of Paris? (population divided by area)")

    print("\n\n")
    print("=" * 60)
    print("MODERN REACT (Native tool calling)")
    print("=" * 60)
    run_modern_react_agent("What is the population density of Paris? (population divided by area)")
```

## Exercise

### Build a ReAct Debugging Agent

Create a ReAct agent that can debug Python code by:

1. **Tools available:**
   - `run_code(code: str)` -- Execute Python code and return stdout + stderr
   - `read_error(error_text: str)` -- Analyze an error message (just returns the error; the LLM reasons about it)
   - `suggest_fix(original_code: str, fixed_code: str)` -- Present the fix to the user

2. **Test with this buggy code:**
   ```python
   def fibonacci(n):
       if n <= 0:
           return 0
       elif n == 1:
           return 1
       else:
           return fibonacci(n-1) + fibonacci(n-3)  # Bug: should be n-2

   result = fibonacci(10)
   assert result == 55, f"Expected 55, got {result}"
   ```

3. **Expected behavior:**
   - Thought: "Let me run the code to see what happens"
   - Action: run_code(buggy code)
   - Observation: AssertionError: Expected 55, got 28
   - Thought: "The fibonacci function is returning wrong values. Let me check the recursive case..."
   - ... (continues reasoning and fixing)

4. **Log the full trace** (all thoughts, actions, observations) and print it at the end

<details>
<summary>Hint</summary>
For `run_code`, use `subprocess.run()` with `capture_output=True` to safely execute code. Set a timeout to prevent infinite loops. The key is writing a good system prompt that instructs the agent to: (1) run the code first, (2) analyze the error, (3) reason about the bug, (4) fix and re-run to verify, (5) present the fix.
</details>

## What's Next

ReAct is great for step-by-step tasks, but some problems need upfront planning. The next topic covers Planning Agents -- agents that create a plan before executing, enabling them to tackle more complex, multi-step challenges.
