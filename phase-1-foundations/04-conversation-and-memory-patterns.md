# 04: Conversation & Memory Patterns

## Overview

Memory is what allows agents to maintain context, learn from past interactions, and handle long-running tasks. Without memory, every agent interaction starts from zero. This topic covers the different types of memory agents use, from simple conversation history to sophisticated vector-based long-term memory, and how to implement each pattern effectively.

## Key Concepts

- **Short-Term Memory**: The conversation history within a single session (context window)
- **Long-Term Memory**: Persistent storage that survives across sessions (databases, vector stores)
- **Working Memory**: Temporary scratchpad for the current task (like a notepad)
- **Episodic Memory**: Records of past interactions and their outcomes
- **Semantic Memory**: Knowledge stored in vector databases for retrieval
- **Context Window Management**: Strategies for staying within token limits

## Explanation

### Memory Types for Agents

```
┌─────────────────────────────────────────────────┐
│                 AGENT MEMORY                     │
│                                                  │
│  ┌─────────────┐  ┌──────────────┐              │
│  │ Short-Term   │  │ Working      │   In-session │
│  │ (messages)   │  │ (scratchpad) │              │
│  └─────────────┘  └──────────────┘              │
│  ─────────────────────────────────────────────  │
│  ┌─────────────┐  ┌──────────────┐              │
│  │ Long-Term    │  │ Episodic     │  Persistent  │
│  │ (vector DB)  │  │ (event log)  │              │
│  └─────────────┘  └──────────────┘              │
└─────────────────────────────────────────────────┘
```

### 1. Short-Term Memory (Conversation Buffer)

The simplest form -- just keep the full conversation history in the messages list:

```python
messages = [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "What is Python?"},
    {"role": "assistant", "content": "Python is a programming language..."},
    {"role": "user", "content": "What are its main features?"},
    # The LLM can see the full conversation above
]
```

**Problem**: Context windows have limits. A long conversation will eventually exceed the limit.

### 2. Conversation Summarization

When the conversation gets too long, summarize older messages:

```
Strategy: Sliding Window + Summary
┌──────────────────────────────────────┐
│ [System Prompt]                       │
│ [Summary of messages 1-20]            │  <- Compressed
│ [Message 21]                          │
│ [Message 22]                          │  <- Recent messages
│ [Message 23]                          │     kept in full
│ [Current message]                     │
└──────────────────────────────────────┘
```

### 3. Vector Store Memory (Semantic Memory)

For long-term memory that persists across sessions, use embeddings and vector databases:

```
User says: "How do I fix the login bug?"
    │
    ▼
[Embed the query] ──> Vector: [0.12, -0.34, 0.56, ...]
    │
    ▼
[Search vector DB] ──> Find similar past interactions
    │
    ▼
Results:
  - "3 weeks ago: Fixed login bug by updating auth middleware"
  - "Last month: Login issues caused by expired JWT tokens"
    │
    ▼
[Inject relevant memories into prompt]
```

### 4. Working Memory (Scratchpad)

A temporary space for the agent to track its current task state:

```python
working_memory = {
    "current_task": "Analyze Q3 sales data",
    "steps_completed": ["fetched data", "cleaned nulls"],
    "steps_remaining": ["calculate totals", "generate chart"],
    "intermediate_results": {"total_rows": 1523, "null_count": 12},
    "notes": "Customer asked for monthly breakdown"
}
```

This gets injected into the system prompt or as a message at each step.

### Context Window Management Strategies

| Strategy | How It Works | Trade-off |
|----------|-------------|-----------|
| **Truncation** | Drop oldest messages | Loses early context |
| **Summarization** | Summarize old messages via LLM | Costs extra API calls |
| **Sliding Window** | Keep last N messages | Simple but rigid |
| **RAG-based** | Store all messages, retrieve relevant ones | Most flexible, more complex |
| **Token Counting** | Monitor token usage, compress when near limit | Precise control |

## Example

```python
import openai
import json
import numpy as np
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()

client = openai.OpenAI()

# ============================================================
# PATTERN 1: Conversation with Summarization
# ============================================================

class ConversationMemory:
    """Manages conversation history with automatic summarization."""

    def __init__(self, system_prompt: str, max_messages: int = 20):
        self.system_prompt = system_prompt
        self.max_messages = max_messages
        self.messages = [{"role": "system", "content": system_prompt}]
        self.summary = ""

    def add_message(self, role: str, content: str):
        self.messages.append({"role": role, "content": content})

        # Check if we need to summarize
        non_system = [m for m in self.messages if m["role"] != "system"]
        if len(non_system) > self.max_messages:
            self._summarize()

    def _summarize(self):
        """Summarize older messages to free up context space."""
        # Take the oldest half of messages to summarize
        non_system = [m for m in self.messages if m["role"] != "system"]
        to_summarize = non_system[:len(non_system) // 2]
        to_keep = non_system[len(non_system) // 2:]

        # Use LLM to create summary
        summary_prompt = f"""Summarize this conversation concisely, preserving key facts, decisions, and context:

Previous summary: {self.summary or 'None'}

Messages to summarize:
{json.dumps(to_summarize, indent=2)}"""

        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": summary_prompt}],
            temperature=0,
        )

        self.summary = response.choices[0].message.content

        # Rebuild messages with summary
        self.messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "system", "content": f"Conversation summary so far: {self.summary}"},
            *to_keep
        ]
        print(f"[Memory] Summarized {len(to_summarize)} messages. Keeping {len(to_keep)}.")

    def get_messages(self) -> list:
        return self.messages


# ============================================================
# PATTERN 2: Simple Vector Memory (using OpenAI embeddings)
# ============================================================

class VectorMemory:
    """Simple vector-based long-term memory using cosine similarity."""

    def __init__(self):
        self.memories = []  # List of {"text": str, "embedding": list, "metadata": dict}

    def _get_embedding(self, text: str) -> list:
        """Get embedding vector for text."""
        response = client.embeddings.create(
            model="text-embedding-3-small",
            input=text
        )
        return response.data[0].embedding

    def _cosine_similarity(self, a: list, b: list) -> float:
        """Calculate cosine similarity between two vectors."""
        a, b = np.array(a), np.array(b)
        return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

    def store(self, text: str, metadata: dict = None):
        """Store a memory with its embedding."""
        embedding = self._get_embedding(text)
        self.memories.append({
            "text": text,
            "embedding": embedding,
            "metadata": metadata or {},
            "timestamp": datetime.now().isoformat()
        })
        print(f"[VectorMemory] Stored: {text[:50]}...")

    def search(self, query: str, top_k: int = 3) -> list:
        """Search for relevant memories."""
        if not self.memories:
            return []

        query_embedding = self._get_embedding(query)

        # Calculate similarity for each memory
        scored = []
        for mem in self.memories:
            score = self._cosine_similarity(query_embedding, mem["embedding"])
            scored.append((score, mem))

        # Sort by similarity (highest first)
        scored.sort(key=lambda x: x[0], reverse=True)

        return [
            {"text": mem["text"], "score": round(score, 3), "metadata": mem["metadata"]}
            for score, mem in scored[:top_k]
        ]


# ============================================================
# PATTERN 3: Working Memory (Scratchpad)
# ============================================================

class WorkingMemory:
    """Scratchpad for tracking current task state."""

    def __init__(self):
        self.state = {
            "current_goal": None,
            "plan": [],
            "completed_steps": [],
            "findings": [],
            "notes": []
        }

    def set_goal(self, goal: str):
        self.state["current_goal"] = goal

    def add_plan_step(self, step: str):
        self.state["plan"].append(step)

    def complete_step(self, step: str, result: str):
        self.state["completed_steps"].append({"step": step, "result": result})

    def add_finding(self, finding: str):
        self.state["findings"].append(finding)

    def to_prompt(self) -> str:
        """Convert working memory to text for injection into the prompt."""
        return f"""## Current Working Memory
**Goal:** {self.state['current_goal']}
**Plan:** {json.dumps(self.state['plan'])}
**Completed:** {json.dumps(self.state['completed_steps'])}
**Findings:** {json.dumps(self.state['findings'])}"""

    def clear(self):
        self.__init__()


# ============================================================
# Putting it all together: Agent with multiple memory types
# ============================================================

class MemoryAgent:
    """Agent that uses conversation memory + vector memory + working memory."""

    def __init__(self):
        self.conversation = ConversationMemory(
            system_prompt="You are a helpful research assistant with access to your past memories.",
            max_messages=10
        )
        self.vector_memory = VectorMemory()
        self.working_memory = WorkingMemory()

    def chat(self, user_message: str) -> str:
        # Search long-term memory for relevant context
        relevant_memories = self.vector_memory.search(user_message, top_k=2)

        # Build context with all memory types
        memory_context = ""
        if relevant_memories:
            memory_context += "\n## Relevant Past Memories:\n"
            for mem in relevant_memories:
                memory_context += f"- (relevance: {mem['score']}) {mem['text']}\n"

        if self.working_memory.state["current_goal"]:
            memory_context += "\n" + self.working_memory.to_prompt()

        # Add memory context as a system message
        if memory_context:
            enriched_message = f"{user_message}\n\n---\n[Context from memory]{memory_context}"
        else:
            enriched_message = user_message

        self.conversation.add_message("role", enriched_message)

        # Get LLM response
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=self.conversation.get_messages(),
            temperature=0.3,
        )

        assistant_message = response.choices[0].message.content
        self.conversation.add_message("assistant", assistant_message)

        # Store this interaction in long-term memory
        self.vector_memory.store(
            f"User asked: {user_message}\nAssistant answered: {assistant_message[:200]}",
            metadata={"type": "conversation"}
        )

        return assistant_message


if __name__ == "__main__":
    agent = MemoryAgent()

    # Simulate a conversation
    print("Response 1:", agent.chat("What are the best practices for API design?"))
    print("\n---\n")
    print("Response 2:", agent.chat("How about authentication specifically?"))
    print("\n---\n")
    # This should retrieve memory from the first interaction
    print("Response 3:", agent.chat("Remind me what we discussed about APIs"))
```

## Exercise

### Build a Persistent Memory Agent

Create an agent that maintains memory across "sessions" (simulated restarts):

1. **Implement three memory types:**
   - **Conversation buffer** with summarization (max 10 messages before summarizing)
   - **Fact memory** using a simple JSON file (key-value pairs the agent remembers)
   - **Vector memory** using embeddings for semantic search

2. **The agent should have two tools:**
   - `remember(key: str, value: str)` -- Store a fact in persistent memory
   - `recall(query: str)` -- Search both fact memory and vector memory

3. **Test scenario:**
   ```
   Session 1:
   User: "My name is Alex and I work at TechCorp as a backend engineer"
   User: "I prefer Python over JavaScript"
   User: "My current project is migrating from REST to GraphQL"

   Session 2 (simulate restart by clearing conversation history):
   User: "What do you remember about me?"
   -> Should recall name, company, preferences, and project

   User: "What programming language should I use for my project?"
   -> Should recommend Python based on remembered preferences
   ```

4. **Save fact memory to a JSON file** so it survives between runs

<details>
<summary>Hint</summary>
For the JSON fact memory, use a simple dictionary saved with `json.dump()`. The `remember` tool should update this file. The `recall` tool should search both the JSON facts (exact key match) and vector memory (semantic search). In the system prompt, instruct the agent to proactively use `remember` when the user shares personal information or preferences.
</details>

## What's Next

With foundations complete -- agents, LLMs, tools, and memory -- you're ready to learn the core agent patterns. The next phase starts with the ReAct pattern, the most fundamental agent reasoning loop.
