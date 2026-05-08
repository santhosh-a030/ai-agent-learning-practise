# 01: What Are AI Agents?

## Overview

An AI agent is a system that uses a Large Language Model (LLM) as its core reasoning engine to autonomously decide what actions to take, execute those actions, observe results, and iterate until a goal is achieved. Unlike a simple chatbot that responds to a single prompt, an agent operates in a loop and can use tools, maintain state, and make decisions across multiple steps.

Understanding what agents are -- and what they are not -- is the foundation for everything else in this course.

## Key Concepts

- **Agent Loop**: The core cycle of Perceive -> Think -> Act -> Observe that drives autonomous behavior
- **Agent vs Chatbot**: Chatbots respond to single turns; agents pursue goals across multiple steps
- **Types of Agents**: Reactive (stimulus-response), Deliberative (planning-based), Hybrid
- **Autonomy Spectrum**: From fully manual to fully autonomous, with human-in-the-loop in between
- **Environment**: The external world the agent interacts with (APIs, databases, file systems, web)
- **Tool Use**: The mechanism by which agents take actions in their environment

## Explanation

### The Agent Loop

Every AI agent follows the same fundamental pattern:

```
┌─────────────────────────────┐
│         AGENT LOOP          │
│                             │
│  1. PERCEIVE (get input)    │
│         ↓                   │
│  2. THINK (LLM reasoning)   │
│         ↓                   │
│  3. ACT (call tools/APIs)   │
│         ↓                   │
│  4. OBSERVE (get results)   │
│         ↓                   │
│  5. REPEAT or FINISH        │
└─────────────────────────────┘
```

The agent receives a task, reasons about what to do, takes an action (like calling an API or searching the web), observes the result, and then decides whether to take another action or return a final answer.

### Agent vs Chatbot

| Aspect | Chatbot | Agent |
|--------|---------|-------|
| Interaction | Single turn Q&A | Multi-step goal pursuit |
| Tools | None (just text) | Can call APIs, search, write code |
| Memory | Limited to conversation | Can persist state across sessions |
| Autonomy | Responds to prompts | Decides its own next steps |
| Error Handling | Returns best guess | Retries, adapts, self-corrects |

### Types of Agents

1. **Reactive Agents**: Respond directly to stimuli without planning ahead. Think of a customer service bot that matches patterns to responses. Fast but limited.

2. **Deliberative Agents**: Plan before acting. They decompose tasks, create strategies, and reason about the best approach. Slower but more capable for complex tasks.

3. **Hybrid Agents**: Combine reactive and deliberative approaches. They have quick responses for common cases but can switch to planning mode for complex situations.

### The Autonomy Spectrum

```
Fully Manual ←──────────────────────────→ Fully Autonomous
     │              │              │              │
  Copilot    Human-in-Loop    Supervised    Autonomous
  (suggests)  (approves)     (monitors)    (independent)
```

Most production agents today operate in the "Human-in-the-Loop" or "Supervised" range. Fully autonomous agents are still emerging.

### Key Components of an Agent System

1. **LLM (Brain)**: The reasoning engine that processes information and makes decisions
2. **Tools**: Functions the agent can call to interact with the outside world
3. **Memory**: Short-term (conversation context) and long-term (persistent storage)
4. **Orchestrator**: The code that manages the agent loop, routing, and state
5. **Prompt/Instructions**: The system prompt that defines the agent's behavior and constraints

## Example

Here's a minimal agent implementation from scratch to illustrate the core loop:

```python
import openai
import json
from dotenv import load_dotenv

load_dotenv()

client = openai.OpenAI()

# Define tools the agent can use
tools = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get current weather for a city",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name"}
                },
                "required": ["city"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "get_population",
            "description": "Get population of a city",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "City name"}
                },
                "required": ["city"]
            }
        }
    }
]

# Simulated tool implementations
def get_weather(city: str) -> str:
    # In a real agent, this would call a weather API
    data = {"London": "15C, Cloudy", "Tokyo": "22C, Sunny", "NYC": "18C, Rainy"}
    return data.get(city, f"Weather data not available for {city}")

def get_population(city: str) -> str:
    data = {"London": "8.9 million", "Tokyo": "13.9 million", "NYC": "8.3 million"}
    return data.get(city, f"Population data not available for {city}")

# Map function names to actual functions
tool_map = {
    "get_weather": get_weather,
    "get_population": get_population,
}

def run_agent(user_task: str, max_steps: int = 5):
    """A minimal agent loop that reasons and acts until task is complete."""

    messages = [
        {"role": "system", "content": "You are a helpful assistant. Use the available tools to answer the user's question completely."},
        {"role": "user", "content": user_task}
    ]

    for step in range(max_steps):
        print(f"\n--- Step {step + 1} ---")

        # THINK: Let the LLM decide what to do
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages,
            tools=tools,
        )

        message = response.choices[0].message
        messages.append(message)

        # CHECK: Did the agent decide to use tools or give a final answer?
        if not message.tool_calls:
            # Agent is done -- return the final answer
            print(f"Final Answer: {message.content}")
            return message.content

        # ACT: Execute each tool call
        for tool_call in message.tool_calls:
            func_name = tool_call.function.name
            func_args = json.loads(tool_call.function.arguments)

            print(f"Calling tool: {func_name}({func_args})")

            # Execute the tool
            result = tool_map[func_name](**func_args)

            print(f"Result: {result}")

            # OBSERVE: Feed the result back to the agent
            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": result
            })

    return "Agent reached max steps without completing the task."

# Run the agent
if __name__ == "__main__":
    # This task requires the agent to use MULTIPLE tools
    result = run_agent("Compare the weather and population of London and Tokyo")
```

**What happens when you run this:**
1. The LLM receives the task and decides it needs weather + population for both cities
2. It calls `get_weather("London")` and `get_weather("Tokyo")`
3. It observes the results, then calls `get_population("London")` and `get_population("Tokyo")`
4. With all data gathered, it composes a comparison and returns the final answer

This is the agent loop in action -- the LLM decides what tools to call and when to stop.

## Exercise

### Build a Simple Research Agent

Create an agent that can answer questions by using two tools:

1. **`search_wikipedia(query: str)`** -- Returns a short summary (you can simulate this with a dictionary of topics)
2. **`calculate(expression: str)`** -- Evaluates a math expression using Python's `eval()` (be careful with this in production!)

**Requirements:**
- The agent should be able to answer questions like: "What is the area of France in square miles? Convert it to square kilometers."
- It should use `search_wikipedia` to find the area, then `calculate` to do the conversion
- Implement the full agent loop with a maximum of 5 steps
- Print each step so you can see the agent's reasoning

**Hint:**
<details>
<summary>Click to reveal hint</summary>
Structure your tool definitions following the OpenAI function calling format shown in the example. For the calculate tool, you can use `eval()` on the expression string. The agent should naturally chain the tools -- first searching for information, then calculating with the results.
</details>

## What's Next

Now that you understand what agents are and how the agent loop works, the next topic covers the LLM fundamentals you need to build effective agents -- prompting, tokens, context windows, and structured outputs.
