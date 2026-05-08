# 04: Anthropic Claude Agent SDK

## Overview

The Anthropic Agent SDK (`claude-agent-sdk`) is Anthropic's framework for building agentic applications with Claude. It provides a streamlined way to create agents that leverage Claude's unique capabilities: extended thinking (chain-of-thought before responding), native tool use, computer use, and integration with the Model Context Protocol (MCP). The SDK handles the agent loop, tool execution, and conversation management.

## Key Concepts

- **Agent**: A Claude-powered agent with instructions, tools, and model configuration
- **Tool Use**: Claude's native function calling with structured input/output schemas
- **Extended Thinking**: Claude's ability to reason step-by-step before responding (visible or hidden)
- **Computer Use**: Claude can interact with desktop environments (screenshots + mouse/keyboard)
- **MCP Integration**: Connect agents to external tools and resources via MCP servers
- **Streaming**: Real-time token streaming for responsive agent interactions

## Explanation

### Claude's Agent Capabilities

```
┌─────────────────────────────────────────────┐
│           Claude Agent Architecture          │
│                                              │
│  ┌──────────────────────────────────────┐   │
│  │         Extended Thinking             │   │
│  │  (Claude reasons before responding)   │   │
│  └──────────────────────────────────────┘   │
│                    ↓                         │
│  ┌──────────────────────────────────────┐   │
│  │           Tool Use                    │   │
│  │  ┌──────┐ ┌───────┐ ┌──────────┐   │   │
│  │  │Custom│ │ MCP   │ │Computer │    │   │
│  │  │Tools │ │Tools  │ │  Use    │    │   │
│  │  └──────┘ └───────┘ └──────────┘   │   │
│  └──────────────────────────────────────┘   │
│                    ↓                         │
│  ┌──────────────────────────────────────┐   │
│  │     Response (text + tool calls)      │   │
│  └──────────────────────────────────────┘   │
└─────────────────────────────────────────────┘
```

### Claude vs OpenAI Tool Calling

| Feature | Claude | OpenAI |
|---------|--------|--------|
| Tool format | `input_schema` | `parameters` |
| Parallel tools | Yes | Yes |
| Streaming tools | Yes | Yes |
| Extended thinking | Native | Not available |
| Computer use | Native | Not available |
| MCP support | Native | Via third-party |
| Token counting | Exact via API | Via tiktoken library |

### Using the Anthropic SDK Directly

While the Agent SDK provides high-level abstractions, understanding the raw Anthropic SDK is essential:

```python
import anthropic

client = anthropic.Anthropic()

# Claude's tool use format
tools = [
    {
        "name": "get_weather",
        "description": "Get weather for a location",
        "input_schema": {
            "type": "object",
            "properties": {
                "location": {"type": "string"}
            },
            "required": ["location"]
        }
    }
]

# Make a request with tools
response = client.messages.create(
    model="claude-sonnet-4-6-20250514",
    max_tokens=1024,
    tools=tools,
    messages=[{"role": "user", "content": "What's the weather in London?"}]
)
```

### Extended Thinking

Claude can "think" before responding, showing its reasoning process:

```python
response = client.messages.create(
    model="claude-sonnet-4-6-20250514",
    max_tokens=16000,
    thinking={
        "type": "enabled",
        "budget_tokens": 10000  # Max tokens for thinking
    },
    messages=[{"role": "user", "content": "Solve this complex problem..."}]
)

# Response includes thinking blocks
for block in response.content:
    if block.type == "thinking":
        print(f"Thinking: {block.thinking}")
    elif block.type == "text":
        print(f"Response: {block.text}")
```

### Computer Use

Claude can interact with computer interfaces:

```python
# Claude can see screenshots and control mouse/keyboard
tools = [
    {"type": "computer_20250124", "name": "computer", "display_width_px": 1920, "display_height_px": 1080},
    {"type": "text_editor_20250124", "name": "str_replace_editor"},
    {"type": "bash_20250124", "name": "bash"},
]
```

## Example

```python
import anthropic
import json
from dotenv import load_dotenv

load_dotenv()

client = anthropic.Anthropic()

# ============================================================
# Example 1: Basic Agent with Tool Use
# ============================================================

def run_claude_agent(user_message: str, tools: list, tool_handlers: dict,
                     system_prompt: str = "You are a helpful assistant.",
                     max_steps: int = 10):
    """Run a Claude agent with tool use loop."""

    messages = [{"role": "user", "content": user_message}]

    print(f"\nUser: {user_message}")
    print("-" * 50)

    for step in range(max_steps):
        # Call Claude
        response = client.messages.create(
            model="claude-sonnet-4-6-20250514",
            max_tokens=4096,
            system=system_prompt,
            tools=tools,
            messages=messages,
        )

        # Process the response
        assistant_content = response.content
        messages.append({"role": "assistant", "content": assistant_content})

        # Check for tool use
        tool_use_blocks = [b for b in assistant_content if b.type == "tool_use"]
        text_blocks = [b for b in assistant_content if b.type == "text"]

        # Print any text output
        for block in text_blocks:
            if block.text:
                print(f"\n[Claude] {block.text}")

        # If no tool calls, we're done
        if not tool_use_blocks:
            final_text = " ".join(b.text for b in text_blocks if b.text)
            return final_text

        # Execute tools and collect results
        tool_results = []
        for tool_block in tool_use_blocks:
            tool_name = tool_block.name
            tool_input = tool_block.input

            print(f"\n  [Tool] {tool_name}({json.dumps(tool_input)})")

            # Execute the tool
            handler = tool_handlers.get(tool_name)
            if handler:
                try:
                    result = handler(**tool_input)
                except Exception as e:
                    result = f"Error: {str(e)}"
            else:
                result = f"Unknown tool: {tool_name}"

            print(f"  [Result] {str(result)[:200]}")

            tool_results.append({
                "type": "tool_result",
                "tool_use_id": tool_block.id,
                "content": str(result),
            })

        # Feed tool results back
        messages.append({"role": "user", "content": tool_results})

    return "Max steps reached"


# ============================================================
# Example 2: Research Agent with Extended Thinking
# ============================================================

def run_thinking_agent(question: str):
    """Agent that uses extended thinking for complex reasoning."""

    tools = [
        {
            "name": "search",
            "description": "Search for information on a topic",
            "input_schema": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query"}
                },
                "required": ["query"]
            }
        },
        {
            "name": "calculate",
            "description": "Evaluate a math expression",
            "input_schema": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "Math expression"}
                },
                "required": ["expression"]
            }
        }
    ]

    def search(query: str) -> str:
        data = {
            "python popularity": "Python is the #1 most popular language (TIOBE 2025), used by 51% of developers.",
            "python performance": "Python is 10-100x slower than C/C++ for CPU-bound tasks. PyPy offers 4x speedup.",
            "python async": "Python asyncio handles 10,000+ concurrent connections. FastAPI benchmarks: 8000 req/s.",
        }
        for key, val in data.items():
            if any(w in query.lower() for w in key.split()):
                return val
        return f"No results for: {query}"

    def calculate(expression: str) -> str:
        try:
            return str(eval(expression))
        except Exception as e:
            return f"Error: {e}"

    tool_handlers = {"search": search, "calculate": calculate}

    messages = [{"role": "user", "content": question}]

    print(f"\nQuestion: {question}")
    print("=" * 50)

    for step in range(5):
        response = client.messages.create(
            model="claude-sonnet-4-6-20250514",
            max_tokens=16000,
            thinking={
                "type": "enabled",
                "budget_tokens": 8000
            },
            system="You are a thorough research analyst. Use tools to gather data and think deeply before answering.",
            tools=tools,
            messages=messages,
        )

        assistant_content = response.content
        messages.append({"role": "assistant", "content": assistant_content})

        tool_use_blocks = []
        for block in assistant_content:
            if block.type == "thinking":
                print(f"\n[Thinking] {block.thinking[:300]}...")
            elif block.type == "text":
                print(f"\n[Response] {block.text}")
            elif block.type == "tool_use":
                tool_use_blocks.append(block)
                print(f"\n[Tool] {block.name}({json.dumps(block.input)})")

        if not tool_use_blocks:
            return

        # Execute tools
        tool_results = []
        for block in tool_use_blocks:
            handler = tool_handlers.get(block.name)
            result = handler(**block.input) if handler else "Unknown tool"
            print(f"[Result] {result}")
            tool_results.append({
                "type": "tool_result",
                "tool_use_id": block.id,
                "content": str(result),
            })

        messages.append({"role": "user", "content": tool_results})


# ============================================================
# Example 3: Streaming Agent
# ============================================================

def run_streaming_agent(question: str):
    """Agent with streaming responses for real-time output."""

    print(f"\nQuestion: {question}")
    print("-" * 50)
    print("[Streaming] ", end="", flush=True)

    with client.messages.stream(
        model="claude-sonnet-4-6-20250514",
        max_tokens=1024,
        system="You are a concise, helpful assistant.",
        messages=[{"role": "user", "content": question}],
    ) as stream:
        for text in stream.text_stream:
            print(text, end="", flush=True)

    print()  # Newline after stream


# ============================================================
# Example 4: Multi-Tool Agent
# ============================================================

def run_full_agent():
    """Complete agent with multiple tools."""

    tools = [
        {
            "name": "search_docs",
            "description": "Search technical documentation. Use for API references, library docs, etc.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "query": {"type": "string"},
                    "language": {"type": "string", "enum": ["python", "javascript", "rust"]}
                },
                "required": ["query"]
            }
        },
        {
            "name": "run_code",
            "description": "Execute a Python code snippet and return the output.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "code": {"type": "string", "description": "Python code to execute"}
                },
                "required": ["code"]
            }
        },
        {
            "name": "write_file",
            "description": "Write content to a file.",
            "input_schema": {
                "type": "object",
                "properties": {
                    "filename": {"type": "string"},
                    "content": {"type": "string"}
                },
                "required": ["filename", "content"]
            }
        }
    ]

    def search_docs(query: str, language: str = "python") -> str:
        return f"[Docs] {language}: {query} - Found relevant documentation with examples."

    def run_code(code: str) -> str:
        import subprocess
        try:
            result = subprocess.run(
                ["python", "-c", code],
                capture_output=True, text=True, timeout=10
            )
            output = result.stdout or result.stderr
            return output if output else "Code executed successfully (no output)"
        except subprocess.TimeoutExpired:
            return "Error: Code execution timed out (10s limit)"
        except Exception as e:
            return f"Error: {str(e)}"

    def write_file(filename: str, content: str) -> str:
        return f"[Simulated] Would write {len(content)} chars to {filename}"

    tool_handlers = {
        "search_docs": search_docs,
        "run_code": run_code,
        "write_file": write_file,
    }

    result = run_claude_agent(
        user_message="Write a Python function that generates the first N prime numbers using the Sieve of Eratosthenes. Test it with N=20 and show the output.",
        tools=tools,
        tool_handlers=tool_handlers,
        system_prompt="""You are a senior Python developer assistant. You can search documentation, run code, and write files.
Always test your code by running it before presenting it to the user.
Write clean, well-commented code.""",
    )

    return result


if __name__ == "__main__":
    # Example 1: Basic tool use
    print("=" * 60)
    print("EXAMPLE 1: Basic Agent")
    print("=" * 60)

    tools = [
        {
            "name": "get_weather",
            "description": "Get current weather for a city",
            "input_schema": {
                "type": "object",
                "properties": {
                    "city": {"type": "string"}
                },
                "required": ["city"]
            }
        }
    ]

    def get_weather(city: str) -> str:
        weather = {"London": "15C, Cloudy", "Tokyo": "22C, Sunny"}
        return weather.get(city, f"No data for {city}")

    run_claude_agent(
        "What's the weather in London and Tokyo?",
        tools=tools,
        tool_handlers={"get_weather": get_weather},
    )

    # Example 2: Extended thinking
    print("\n" + "=" * 60)
    print("EXAMPLE 2: Thinking Agent")
    print("=" * 60)
    run_thinking_agent("Is Python good for building high-performance web APIs? Consider the tradeoffs.")

    # Example 3: Streaming
    print("\n" + "=" * 60)
    print("EXAMPLE 3: Streaming")
    print("=" * 60)
    run_streaming_agent("Explain the difference between async and threading in Python in 3 sentences.")

    # Example 4: Full agent
    print("\n" + "=" * 60)
    print("EXAMPLE 4: Full Agent")
    print("=" * 60)
    run_full_agent()
```

## Exercise

### Build a Code Review Agent with Claude

Create a Claude-powered code review agent that:

1. **Uses Extended Thinking** to deeply analyze code before reviewing
2. **Has these tools:**
   - `read_file(path: str)` -- Read a source file
   - `run_tests(test_file: str)` -- Run test suite and return results
   - `search_best_practices(topic: str)` -- Look up coding best practices
   - `suggest_fix(file: str, line: int, suggestion: str)` -- Record a suggestion

3. **Review Process:**
   - Read the code file
   - Think deeply about potential issues (using extended thinking)
   - Search for relevant best practices
   - Run tests if available
   - Provide structured review with:
     - Security issues (critical)
     - Bug risks (high)
     - Performance concerns (medium)
     - Style suggestions (low)

4. **Output format:**
   ```
   ## Code Review: <filename>

   ### Critical Issues
   - Line X: [description] → [fix]

   ### Recommendations
   - ...

   ### Overall Score: X/10
   ```

5. **Test with a sample Python file** that has intentional issues (SQL injection, no error handling, inefficient loops)

<details>
<summary>Hint</summary>
Use `thinking={"type": "enabled", "budget_tokens": 10000}` for deep analysis. Structure the system prompt to guide Claude through a systematic review process. For the `search_best_practices` tool, create a dictionary of common best practices (OWASP for security, PEP 8 for style, etc.). The key is giving Claude enough thinking budget to reason about subtle bugs.
</details>

## What's Next

With all four major frameworks covered (LangGraph, CrewAI, OpenAI SDK, Claude SDK), you're ready to move into multi-agent systems -- Phase 4 covers architectures, communication patterns, and human-in-the-loop design.
