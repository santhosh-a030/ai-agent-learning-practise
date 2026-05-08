# 02: Agent Communication

## Overview

In multi-agent systems, how agents communicate is just as important as what they can do individually. This topic covers the patterns for passing information between agents: message passing, shared state, event-driven communication, and handoff protocols. Good communication design prevents information loss, reduces redundancy, and keeps agents aligned toward the shared goal.

## Key Concepts

- **Message Passing**: Agents send structured messages to each other directly
- **Shared State**: Agents read from and write to a common state store
- **Event-Driven**: Agents publish events; interested agents subscribe and react
- **Handoffs**: One agent formally transfers control to another
- **Communication Protocols**: Structured formats for inter-agent messages
- **State Synchronization**: Keeping all agents aligned on the current state

## Explanation

### Communication Patterns

```
1. DIRECT MESSAGE PASSING
   Agent A ──message──▶ Agent B ──message──▶ Agent C

2. SHARED STATE (Blackboard)
   Agent A ──write──▶ ┌───────────┐ ◀──read── Agent B
                      │  Shared   │
   Agent C ──write──▶ │   State   │ ◀──read── Agent D
                      └───────────┘

3. EVENT-DRIVEN (Pub/Sub)
   Agent A ──publish──▶ Event Bus ──notify──▶ Agent B (subscriber)
                                  ──notify──▶ Agent C (subscriber)

4. HANDOFF (Transfer)
   Agent A ──full context──▶ Agent B (takes over conversation)
```

### Pattern 1: Message Passing

Agents communicate through structured messages:

```python
class AgentMessage:
    sender: str          # Who sent it
    receiver: str        # Who it's for
    type: str           # "request", "response", "info", "error"
    content: str        # The actual message
    metadata: dict      # Task ID, timestamp, priority, etc.
```

**Pros**: Clear communication, easy to trace, agents are decoupled
**Cons**: Requires a message routing system, can get complex

### Pattern 2: Shared State (Blackboard)

All agents read from and write to a common state:

```python
shared_state = {
    "task": "Build a web app",
    "architecture": None,     # Architect writes this
    "code": None,             # Developer writes this
    "test_results": None,     # Tester writes this
    "status": "planning",     # Updated by whoever completes their part
}
```

**Pros**: Simple, all agents see the same state, easy to debug
**Cons**: Potential conflicts (two agents writing simultaneously), tight coupling

### Pattern 3: Event-Driven

Agents publish events without knowing who will consume them:

```python
# Agent A publishes
event_bus.publish("research_complete", {
    "topic": "AI market",
    "findings": [...],
    "agent": "Researcher"
})

# Agent B subscribes and reacts
@event_bus.subscribe("research_complete")
def on_research_done(event):
    # Start writing based on research findings
    write_report(event.data["findings"])
```

**Pros**: Highly decoupled, easy to add new agents, scalable
**Cons**: Harder to trace flow, potential event ordering issues

### Pattern 4: Handoffs

Complete transfer of control from one agent to another:

```python
# Agent A decides it can't handle this
handoff = {
    "from_agent": "General Support",
    "to_agent": "Billing Specialist",
    "reason": "Customer has a billing question",
    "conversation_history": messages,
    "context": {"customer_id": "123", "issue_type": "billing"}
}
```

### Designing Communication Protocols

A good inter-agent message format:

```python
{
    "id": "msg-uuid",
    "timestamp": "2025-01-15T10:30:00Z",
    "from": "researcher",
    "to": "writer",
    "type": "task_result",
    "task_id": "task-001",
    "payload": {
        "findings": [...],
        "confidence": 0.85,
        "sources": [...]
    },
    "requires_response": False
}
```

## Example

```python
import openai
import json
import asyncio
from datetime import datetime
from dataclasses import dataclass, field
from typing import Optional
from dotenv import load_dotenv

load_dotenv()

client = openai.OpenAI()

# ============================================================
# Communication Infrastructure
# ============================================================

@dataclass
class Message:
    """Structured inter-agent message."""
    sender: str
    receiver: str
    msg_type: str  # "request", "response", "update", "handoff"
    content: str
    metadata: dict = field(default_factory=dict)
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())

class MessageBus:
    """Central message router for agents."""

    def __init__(self):
        self.messages: list[Message] = []
        self.subscribers: dict[str, list] = {}  # agent_name -> [callback]

    def send(self, message: Message):
        """Send a message to a specific agent."""
        self.messages.append(message)
        print(f"  [MSG] {message.sender} → {message.receiver}: {message.content[:80]}...")

        # Notify subscribers
        if message.receiver in self.subscribers:
            for callback in self.subscribers[message.receiver]:
                callback(message)

    def subscribe(self, agent_name: str, callback):
        """Subscribe to messages for a specific agent."""
        if agent_name not in self.subscribers:
            self.subscribers[agent_name] = []
        self.subscribers[agent_name].append(callback)

    def get_messages_for(self, agent_name: str) -> list[Message]:
        """Get all messages addressed to an agent."""
        return [m for m in self.messages if m.receiver == agent_name]

    def get_conversation(self, task_id: str) -> list[Message]:
        """Get all messages related to a task."""
        return [m for m in self.messages if m.metadata.get("task_id") == task_id]


class SharedState:
    """Shared blackboard state accessible to all agents."""

    def __init__(self):
        self._state = {}
        self._history = []  # Track all changes

    def read(self, key: str, default=None):
        return self._state.get(key, default)

    def write(self, key: str, value, agent_name: str):
        old_value = self._state.get(key)
        self._state[key] = value
        self._history.append({
            "agent": agent_name,
            "key": key,
            "old_value": str(old_value)[:100] if old_value else None,
            "new_value": str(value)[:100],
            "timestamp": datetime.now().isoformat()
        })
        print(f"  [STATE] {agent_name} wrote '{key}' = {str(value)[:60]}...")

    def read_all(self) -> dict:
        return dict(self._state)

    def get_history(self) -> list:
        return self._history


# ============================================================
# Agents with Communication
# ============================================================

class CommunicatingAgent:
    """Agent that uses message bus and shared state."""

    def __init__(self, name: str, role: str, system_prompt: str,
                 bus: MessageBus, state: SharedState):
        self.name = name
        self.role = role
        self.system_prompt = system_prompt
        self.bus = bus
        self.state = state
        self.inbox = []

        # Subscribe to messages
        bus.subscribe(name, lambda msg: self.inbox.append(msg))

    def process_task(self, task: str, context: str = "") -> str:
        """Process a task using the LLM."""
        # Build context from shared state and messages
        state_context = json.dumps(self.state.read_all(), indent=2, default=str)
        inbox_context = "\n".join(
            f"From {m.sender}: {m.content}" for m in self.inbox[-5:]  # Last 5 messages
        )

        full_prompt = f"""Task: {task}

Current shared state:
{state_context}

Recent messages:
{inbox_context}

Additional context:
{context}"""

        response = client.chat.completions.create(
            model="gpt-4o-mini",
            temperature=0.3,
            messages=[
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": full_prompt}
            ]
        )
        return response.choices[0].message.content

    def send_to(self, receiver: str, content: str, msg_type: str = "update",
                task_id: str = "default"):
        """Send a message to another agent."""
        self.bus.send(Message(
            sender=self.name,
            receiver=receiver,
            msg_type=msg_type,
            content=content,
            metadata={"task_id": task_id}
        ))

    def update_state(self, key: str, value):
        """Write to shared state."""
        self.state.write(key, value, self.name)


# ============================================================
# Example: Software Team with Communication
# ============================================================

def run_communicating_team(requirement: str):
    """Run a team of agents that communicate via messages and shared state."""

    # Infrastructure
    bus = MessageBus()
    state = SharedState()

    # Initialize shared state
    state.write("requirement", requirement, "system")
    state.write("status", "started", "system")

    # Create agents
    architect = CommunicatingAgent(
        "Architect", "System Architect",
        """You are a system architect. Design clean, scalable architectures.
Output: Clear architecture description with components, data flow, and technology choices.
Keep it concise but complete.""",
        bus, state
    )

    developer = CommunicatingAgent(
        "Developer", "Senior Developer",
        """You are a senior developer. Write clean, working Python code based on the architecture.
Output: Complete, runnable code with proper error handling.
Read the architecture from shared state before coding.""",
        bus, state
    )

    reviewer = CommunicatingAgent(
        "Reviewer", "Code Reviewer",
        """You are a code reviewer. Review code for bugs, security issues, and best practices.
Output: List of issues found (if any) and an overall assessment.
If code is acceptable, say 'APPROVED'. If not, list specific issues.""",
        bus, state
    )

    print(f"\nTeam Working On: {requirement}")
    print("=" * 60)

    # Step 1: Architect designs
    print("\n[Phase 1: Architecture]")
    architecture = architect.process_task(
        "Design the system architecture for the given requirement."
    )
    architect.update_state("architecture", architecture)
    architect.send_to("Developer", f"Architecture is ready. Please implement.", task_id="main")
    print(f"  Architect: Design complete")

    # Step 2: Developer implements
    print("\n[Phase 2: Development]")
    code = developer.process_task(
        "Implement the system based on the architecture in shared state."
    )
    developer.update_state("code", code)
    developer.send_to("Reviewer", "Code is ready for review.", task_id="main")
    print(f"  Developer: Implementation complete")

    # Step 3: Reviewer reviews (with feedback loop)
    for review_round in range(1, 3):
        print(f"\n[Phase 3: Review (Round {review_round})]")
        review = reviewer.process_task(
            "Review the code in shared state. Check for bugs, security issues, and best practices."
        )
        reviewer.update_state(f"review_round_{review_round}", review)

        if "APPROVED" in review.upper():
            reviewer.send_to("Developer", "Code approved!", task_id="main")
            print(f"  Reviewer: APPROVED")
            break
        else:
            reviewer.send_to("Developer", f"Revisions needed: {review}", task_id="main")
            print(f"  Reviewer: Revisions requested")

            # Developer fixes
            code = developer.process_task(
                "Fix the issues identified in the review.",
                context=review
            )
            developer.update_state("code", code)
            developer.send_to("Reviewer", "Revised code ready.", task_id="main")

    state.write("status", "complete", "system")

    # Print communication summary
    print(f"\n{'='*60}")
    print("COMMUNICATION SUMMARY")
    print(f"{'='*60}")
    print(f"Total messages: {len(bus.messages)}")
    for msg in bus.messages:
        print(f"  {msg.sender} → {msg.receiver} [{msg.msg_type}]: {msg.content[:60]}...")

    print(f"\nState changes: {len(state.get_history())}")
    for change in state.get_history():
        print(f"  {change['agent']} wrote '{change['key']}'")

    # Return final code
    return state.read("code")


if __name__ == "__main__":
    result = run_communicating_team(
        "Build a Python function that validates email addresses using regex, "
        "with support for common edge cases."
    )
    print(f"\n{'='*60}")
    print("FINAL CODE:")
    print(f"{'='*60}")
    print(result)
```

## Exercise

### Build an Event-Driven Agent Pipeline

Create a multi-agent system that uses event-driven communication:

1. **Infrastructure:**
   - Event bus with publish/subscribe
   - Event types: `task_created`, `research_done`, `draft_ready`, `review_done`, `final_output`

2. **Agents (all subscribe to relevant events):**
   - **Coordinator**: Creates tasks, publishes `task_created`
   - **Researcher**: Subscribes to `task_created`, publishes `research_done`
   - **Writer**: Subscribes to `research_done`, publishes `draft_ready`
   - **Editor**: Subscribes to `draft_ready`, publishes `review_done` or `revision_needed`
   - **Publisher**: Subscribes to `review_done`, publishes `final_output`

3. **Requirements:**
   - Agents should be fully decoupled (only know about event types, not other agents)
   - Support async event processing
   - Log all events with timestamps
   - Handle the editor feedback loop (revision_needed → writer revises → editor re-reviews)

4. **Test with:** "Create a comprehensive guide to Python type hints"

5. **Bonus:** Add a "Monitor" agent that subscribes to ALL events and produces a real-time dashboard of the pipeline status

<details>
<summary>Hint</summary>
Use Python's `asyncio.Queue` for the event bus. Each agent runs as an async task that waits for events. Use a dictionary mapping event types to subscriber callbacks. The editor loop can be handled by having the writer also subscribe to `revision_needed` events. For the monitor, subscribe to "*" (all events) and maintain a status dictionary.
</details>

## What's Next

With communication patterns mastered, the final topic in this phase covers Human-in-the-Loop -- how to build agents that know when to ask for human approval, input, or oversight.
