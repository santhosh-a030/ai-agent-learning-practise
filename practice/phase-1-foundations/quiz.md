# Quiz: AI Agentic Development -- Phase 1 (Foundations)

## Q1: What are the 5 steps of the Agent Loop?

The Agent Loop consists of:
1. **Perceive** -- Receive input (user message, tool results, observations)
2. **Think** -- Use the LLM to reason about what to do next
3. **Act** -- Execute an action (call a tool, API, or function)
4. **Observe** -- Receive and process the result of the action
5. **Repeat or Finish** -- Decide whether to loop again or return the final answer

This is the fundamental cycle that every agent follows, regardless of framework or pattern.

---

## Q2: What is the key difference between a chatbot and an agent?

A **chatbot** responds to a single user message with a single response -- it's one turn of input/output with no tool use, no state tracking, and no multi-step reasoning.

An **agent** pursues a goal across multiple steps. It can:
- Use tools to interact with the external world
- Make decisions about what to do next
- Maintain state across steps
- Self-correct if an action fails
- Decide when the task is complete

The core distinction is **autonomy and looping**: agents operate in a loop until the goal is met, while chatbots are single-turn.

---

## Q3: Why should you use `temperature=0` (or near 0) for most agent tasks?

Temperature controls randomness in the LLM's output. For agents, you want **predictable, consistent behavior**, especially for:
- **Tool calling decisions** -- The agent should reliably choose the right tool
- **Structured output** -- JSON and function arguments must be well-formed
- **Reproducibility** -- Same input should produce the same plan of action

Higher temperatures (0.7+) introduce randomness that can cause the agent to make different (potentially wrong) tool choices on each run. Use higher temperatures only for creative tasks like brainstorming or content generation.

---

## Q4: What's wrong with this tool definition?

```python
tools = [
    {
        "type": "function",
        "function": {
            "name": "do_stuff",
            "description": "Does stuff",
            "parameters": {
                "type": "object",
                "properties": {
                    "input": {"type": "string"}
                },
                "required": ["input"]
            }
        }
    }
]
```

Several problems:
1. **Vague name**: `do_stuff` doesn't tell the LLM when to use this tool. Use verb-noun format like `search_database` or `send_email`.
2. **Useless description**: "Does stuff" gives the LLM no context about when or why to use this tool. Descriptions should explain **when** to use the tool: "Search for customer records by name or email. Use when the user asks about a specific customer."
3. **Generic parameter name**: `input` is meaningless. Use descriptive names like `query`, `email_address`, etc.
4. **No parameter description**: The `input` property lacks a description, making it unclear what the LLM should pass.

The LLM uses these definitions to decide when to call tools and what arguments to provide. Poor definitions lead to wrong or missed tool calls.

---

## Q5: Explain the difference between `tool_choice="auto"`, `"required"`, and `"none"`.

- **`auto`** (default): The LLM decides whether to use a tool or respond directly. It may call zero, one, or multiple tools based on the user's question. Best for general-purpose agents.

- **`required`**: Forces the LLM to call at least one tool -- it cannot respond with plain text. Useful when you always need a tool call (e.g., first step is always a search).

- **`none`**: Prevents the LLM from calling any tools -- it can only respond with text. Useful for final synthesis steps where you want the agent to summarize tool results without making more calls.

You can also force a specific tool: `tool_choice={"type": "function", "function": {"name": "search"}}`.

---

## Q6: What are the three types of agent memory, and when would you use each?

1. **Short-Term Memory (Conversation Buffer)**: The messages list passed to the LLM. Contains the full conversation history for the current session. Use for: maintaining context within a conversation. Limitation: bounded by context window size.

2. **Long-Term Memory (Semantic/Vector Memory)**: Persistent storage using embeddings in a vector database. Survives across sessions. Use for: remembering user preferences, past interactions, accumulated knowledge. Example: using ChromaDB or Pinecone to store and retrieve relevant past conversations.

3. **Working Memory (Scratchpad)**: Temporary state for the current task -- like a notepad tracking what steps have been completed, intermediate results, and pending actions. Use for: complex multi-step tasks where the agent needs to track its progress. Gets cleared when the task is done.

---

## Q7: You're building an agent that runs for 50+ turns. The context window is 128K tokens. What strategies can you use to manage context?

Five strategies (from the topic on Context Window Management):

| Strategy | How | Trade-off |
|----------|-----|-----------|
| **Truncation** | Drop the oldest messages | Simple but loses early context |
| **Summarization** | Use LLM to summarize old messages | Preserves meaning but costs extra API calls |
| **Sliding Window** | Keep only the last N messages | Simple, but arbitrary cutoff |
| **RAG-based** | Store all messages in a vector DB, retrieve relevant ones | Most flexible, more complex |
| **Token Counting** | Monitor usage, compress when near limit | Precise control, but needs token counting logic |

The best approach for a 50+ turn agent is **summarization + working memory**: periodically summarize old messages and maintain a scratchpad of key facts/results. This keeps context small while preserving critical information.

---

## Q8: What happens if a tool call fails? How should an agent handle it?

When a tool fails, you should:
1. **Catch the exception** in your tool execution code
2. **Return the error message** as the tool result (not crash the agent)
3. **Feed the error back to the LLM** so it can reason about what went wrong

```python
try:
    result = tool_func(**args)
except Exception as e:
    result = f"Error: {str(e)}"

messages.append({"role": "tool", "tool_call_id": tc.id, "content": result})
```

The LLM can then:
- Retry with different arguments
- Try a different tool
- Ask the user for clarification
- Report the error gracefully

**Never** silently swallow errors or crash the agent loop. Always let the LLM see what happened.

---

## Q9: What is the difference between OpenAI and Anthropic (Claude) tool definition formats?

**OpenAI format:**
```python
{
    "type": "function",
    "function": {
        "name": "search",
        "description": "...",
        "parameters": {  # <-- "parameters"
            "type": "object",
            "properties": {...},
            "required": [...]
        }
    }
}
```

**Anthropic (Claude) format:**
```python
{
    "name": "search",
    "description": "...",
    "input_schema": {  # <-- "input_schema" (not "parameters")
        "type": "object",
        "properties": {...},
        "required": [...]
    }
}
```

Key differences:
- OpenAI wraps in `{"type": "function", "function": {...}}`, Claude uses a flat structure
- OpenAI uses `parameters`, Claude uses `input_schema`
- Both use JSON Schema for the property definitions themselves

---

## Q10: What are the 5 key components of an agent system?

1. **LLM (Brain)**: The reasoning engine that processes information and makes decisions
2. **Tools**: Functions the agent can call to interact with the outside world (APIs, databases, file systems)
3. **Memory**: Short-term (conversation context), long-term (vector stores), and working (scratchpad)
4. **Orchestrator**: The code that manages the agent loop, routing, tool execution, and state
5. **Prompt/Instructions**: The system prompt that defines the agent's behavior, constraints, and personality

These five components are present in every agent system, whether you build from scratch or use a framework.

---

## Q11: A system prompt has 6 key sections for agents. What are they?

From the Agent System Prompt Structure:

1. **Role Definition**: Who the agent is ("You are a senior data analyst agent...")
2. **Available Tools**: What tools it can use ("You have access to: SQL query, chart generator...")
3. **Behavior Rules**: How it should behave ("Always verify data before presenting...")
4. **Output Format**: How to format responses ("Return results as markdown tables...")
5. **Constraints**: What it must NOT do ("Never modify production data...")
6. **Completion Criteria**: When to stop ("Stop when the user's question is fully answered")

Missing any of these sections leads to unpredictable agent behavior. The most commonly neglected are **constraints** and **completion criteria**.

---

## Q12: What is the difference between embeddings-based (semantic) memory and a simple key-value fact store?

**Key-Value Fact Store:**
- Stores exact facts: `{"name": "Alice", "role": "engineer"}`
- Retrieval is by exact key lookup
- Fast and precise but requires knowing the exact key
- Good for structured, discrete facts

**Embeddings-Based (Semantic) Memory:**
- Stores text as vectors: `"Alice is an engineer at TechCorp"` -> `[0.12, -0.34, ...]`
- Retrieval is by similarity search (cosine distance)
- Can find relevant info even with different wording
- Good for fuzzy/semantic search across many stored memories

**When to use which:**
- Use key-value for user preferences and simple facts ("user prefers dark mode")
- Use vector memory for conversation history search ("what did we discuss about APIs?")
- Best agents combine both: key-value for structured facts + vector for semantic search
