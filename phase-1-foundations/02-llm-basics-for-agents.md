# 02: LLM Basics for Agents

## Overview

Before building agents, you need a solid understanding of how LLMs work and how to control their behavior. This topic covers the practical LLM concepts that directly impact agent design: prompting strategies, token management, context windows, temperature control, and structured outputs. These are the building blocks that make agents reliable and effective.

## Key Concepts

- **System Prompts**: Instructions that define the agent's persona, constraints, and behavior
- **Tokens & Context Windows**: Understanding input/output limits and their cost implications
- **Temperature & Sampling**: Controlling randomness and creativity in LLM outputs
- **Structured Outputs**: Getting JSON, function calls, and predictable formats from LLMs
- **Prompt Engineering for Agents**: Techniques specific to agent system prompts
- **Model Selection**: Choosing the right model for your agent's needs

## Explanation

### System Prompts for Agents

The system prompt is the most critical piece of an agent. It defines:
- **Who** the agent is (role, persona)
- **What** it can do (capabilities, available tools)
- **How** it should behave (constraints, formatting rules)
- **When** to stop (completion criteria)

A well-crafted system prompt is the difference between a useful agent and a chaotic one.

```
Agent System Prompt Structure:
┌──────────────────────────┐
│ 1. Role Definition       │  "You are a data analyst agent..."
│ 2. Available Tools       │  "You have access to: SQL query, chart generator..."
│ 3. Behavior Rules        │  "Always verify data before presenting..."
│ 4. Output Format         │  "Return results as markdown tables..."
│ 5. Constraints           │  "Never modify production data..."
│ 6. Completion Criteria   │  "Stop when the user's question is fully answered"
└──────────────────────────┘
```

### Tokens and Context Windows

Tokens are the units LLMs process. Roughly:
- 1 token ~ 4 characters in English
- 1 token ~ 0.75 words

**Context window** is the total tokens (input + output) a model can handle in one call:

| Model | Context Window | Approximate |
|-------|---------------|-------------|
| GPT-4o | 128K tokens | ~96K words |
| GPT-4o-mini | 128K tokens | ~96K words |
| Claude Sonnet 4 | 200K tokens | ~150K words |
| Claude Opus 4 | 200K tokens | ~150K words |

For agents, context window management is critical because:
- Each loop iteration adds messages to the conversation
- Tool call results consume tokens
- Long-running agents can easily exceed context limits

### Temperature and Sampling

**Temperature** controls randomness in the LLM's output:

| Temperature | Behavior | Best For |
|-------------|----------|----------|
| 0.0 | Deterministic, most likely tokens | Tool calling, structured output, factual queries |
| 0.3-0.5 | Slightly creative but focused | General agent tasks |
| 0.7-1.0 | Creative and varied | Brainstorming, writing |
| > 1.0 | Highly random | Rarely useful for agents |

**For agents, use temperature 0 or near 0.** Agents need predictable, consistent behavior, especially when making tool-calling decisions.

### Structured Outputs

Agents need to produce structured data (not just free text) to:
- Call tools with correct arguments
- Parse results reliably
- Make routing decisions

**Method 1: JSON Mode**
```python
response = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=messages,
    response_format={"type": "json_object"}
)
```

**Method 2: Function/Tool Calling** (preferred for agents)
```python
response = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=messages,
    tools=tool_definitions,  # LLM outputs structured tool calls
)
```

**Method 3: Structured Outputs with Pydantic (OpenAI)**
```python
from pydantic import BaseModel

class AgentDecision(BaseModel):
    thought: str
    action: str
    action_input: dict

response = client.beta.chat.completions.parse(
    model="gpt-4o-mini",
    messages=messages,
    response_format=AgentDecision,
)
```

### Prompt Engineering for Agents

Key techniques for agent system prompts:

1. **Role Anchoring**: Give the agent a clear identity
   ```
   You are a senior Python developer agent that helps debug code.
   ```

2. **Tool Documentation**: Describe tools clearly so the LLM uses them correctly
   ```
   Available tools:
   - run_code(code: str): Executes Python code and returns stdout/stderr
   - read_file(path: str): Reads and returns file contents
   ```

3. **Chain-of-Thought Prompting**: Encourage step-by-step reasoning
   ```
   Before taking any action, think step by step about what you need to do.
   ```

4. **Output Constraints**: Be explicit about formatting
   ```
   Always respond with a JSON object containing "thought" and "action" fields.
   ```

5. **Guardrails**: Set boundaries
   ```
   Never execute destructive commands. Always confirm before deleting files.
   ```

## Example

```python
import openai
from pydantic import BaseModel
from typing import Optional
from dotenv import load_dotenv

load_dotenv()

client = openai.OpenAI()

# --- Demonstrating key LLM concepts for agents ---

# 1. System prompt design for an agent
AGENT_SYSTEM_PROMPT = """You are a code review agent. Your job is to review Python code snippets and provide feedback.

## Your Capabilities
- Analyze code for bugs, style issues, and performance problems
- Suggest improvements with concrete code examples
- Rate code quality on a scale of 1-10

## Rules
- Always explain WHY something is an issue, not just WHAT
- Provide fixed code for every issue you find
- Be constructive, not critical
- If the code is good, say so

## Output Format
Respond with a JSON object:
{
    "quality_score": <1-10>,
    "issues": [{"type": "bug|style|performance", "description": "...", "fix": "..."}],
    "summary": "one-line summary"
}"""

# 2. Using structured outputs with Pydantic
class CodeIssue(BaseModel):
    type: str          # "bug", "style", or "performance"
    description: str
    fix: str

class CodeReview(BaseModel):
    quality_score: int
    issues: list[CodeIssue]
    summary: str

def review_code(code_snippet: str) -> CodeReview:
    """Review code using structured output."""
    response = client.beta.chat.completions.parse(
        model="gpt-4o-mini",
        temperature=0,  # Deterministic for consistent reviews
        messages=[
            {"role": "system", "content": AGENT_SYSTEM_PROMPT},
            {"role": "user", "content": f"Review this code:\n\n```python\n{code_snippet}\n```"}
        ],
        response_format=CodeReview,
    )
    return response.choices[0].message.parsed

# 3. Context window management
def count_tokens_approx(text: str) -> int:
    """Rough token count (4 chars per token)."""
    return len(text) // 4

def manage_context(messages: list, max_tokens: int = 100000) -> list:
    """Trim older messages if context is getting too long."""
    total = sum(count_tokens_approx(m.get("content", "")) for m in messages)

    while total > max_tokens and len(messages) > 2:
        # Keep system prompt (index 0) and latest messages
        removed = messages.pop(1)  # Remove oldest non-system message
        total -= count_tokens_approx(removed.get("content", ""))

    return messages

# --- Run the example ---
if __name__ == "__main__":
    sample_code = """
def get_user_data(user_id):
    import requests
    response = requests.get(f"http://api.example.com/users/{user_id}")
    data = eval(response.text)
    password = data['password']
    print(f"User password: {password}")
    return data
"""

    review = review_code(sample_code)

    print(f"Quality Score: {review.quality_score}/10")
    print(f"Summary: {review.summary}")
    print(f"\nIssues Found: {len(review.issues)}")
    for i, issue in enumerate(review.issues, 1):
        print(f"\n  {i}. [{issue.type.upper()}] {issue.description}")
        print(f"     Fix: {issue.fix}")
```

## Exercise

### Build a Prompt-Optimized Agent

Create an agent that classifies customer support tickets using proper LLM techniques:

1. **Design a system prompt** that:
   - Defines the agent as a support ticket classifier
   - Lists categories: `billing`, `technical`, `account`, `general`
   - Includes priority levels: `low`, `medium`, `high`, `urgent`
   - Specifies the output format

2. **Use structured outputs** (Pydantic or JSON mode) to ensure the response is always parseable:
   ```python
   class TicketClassification(BaseModel):
       category: str
       priority: str
       reasoning: str
       suggested_response: str
   ```

3. **Test with these tickets:**
   - "I can't log into my account and I have a presentation in 30 minutes!"
   - "Just wondering what your refund policy is"
   - "The API is returning 500 errors on all endpoints"

4. **Set temperature to 0** and verify you get consistent results across multiple runs

**Bonus:** Add token counting and print how many tokens each classification uses.

## What's Next

Now that you understand how to control LLMs effectively, the next topic covers tool use and function calling -- the mechanism that gives agents the ability to take real actions in the world.
