# Code Challenges: AI Agentic Development -- Phase 4 (Multi-Agent Systems)

## Challenge 1 (Level 1): Simple Supervisor

**Problem:**
Build a supervisor that coordinates two workers: a "Researcher" and a "Summarizer". The supervisor assigns research to the researcher, then summarization to the summarizer.

## Solution

```python
import openai
from dotenv import load_dotenv

load_dotenv()
client = openai.OpenAI()

def worker(name: str, system: str, task: str, context: str = "") -> str:
    prompt = task + (f"\nContext: {context}" if context else "")
    response = client.chat.completions.create(
        model="gpt-4o-mini", temperature=0.3,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}]
    )
    return response.choices[0].message.content

def supervisor(task: str):
    print(f"Supervisor: {task}\n")

    # Step 1: Research
    research = worker("Researcher", "You are a thorough researcher. Provide detailed findings.", f"Research: {task}")
    print(f"[Researcher] {research[:150]}...\n")

    # Step 2: Summarize
    summary = worker("Summarizer", "Summarize concisely in 3 bullet points.", f"Summarize this research:", research)
    print(f"[Summarizer]\n{summary}")

supervisor("What are the latest trends in edge computing for IoT?")
```

**Key Takeaway:** A supervisor is just: plan → assign → collect → synthesize.

---

## Challenge 2 (Level 2): Message Bus Communication

**Problem:**
Build a message bus that routes messages between agents. Implement `send()`, `subscribe()`, and `get_inbox()`.

## Solution

```python
from dataclasses import dataclass, field
from datetime import datetime

@dataclass
class Message:
    sender: str
    receiver: str
    content: str
    msg_type: str = "info"
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())

class MessageBus:
    def __init__(self):
        self.messages = []
        self.callbacks = {}

    def subscribe(self, agent_name: str, callback):
        self.callbacks.setdefault(agent_name, []).append(callback)

    def send(self, msg: Message):
        self.messages.append(msg)
        print(f"  [MSG] {msg.sender} -> {msg.receiver}: {msg.content[:60]}")
        for cb in self.callbacks.get(msg.receiver, []):
            cb(msg)

    def get_inbox(self, agent_name: str) -> list:
        return [m for m in self.messages if m.receiver == agent_name]

# Demo
bus = MessageBus()
received = []
bus.subscribe("writer", lambda m: received.append(m))

bus.send(Message("researcher", "writer", "Here are the findings about AI agents...", "task_result"))
bus.send(Message("editor", "writer", "Please revise paragraph 2.", "feedback"))

print(f"\nWriter's inbox: {len(bus.get_inbox('writer'))} messages")
print(f"Callback received: {len(received)} messages")
```

**Key Takeaway:** A message bus decouples agents -- they send messages without knowing the receiver's implementation.

---

## Challenge 3 (Level 2): Approval Gate with Risk Classification

**Problem:**
Implement an approval gate that classifies actions by risk and applies different policies.

**Requirements:**
- LOW: auto-approve
- MEDIUM: approve + log
- HIGH: require simulated human approval
- Track all decisions in an audit log

## Solution

```python
from dataclasses import dataclass

@dataclass
class AgentAction:
    name: str
    description: str
    risk: str  # "low", "medium", "high"

class ApprovalGate:
    def __init__(self):
        self.audit = []

    def check(self, action: AgentAction) -> bool:
        if action.risk == "low":
            decision, reviewer = True, "auto"
        elif action.risk == "medium":
            decision, reviewer = True, "auto+notify"
            print(f"  [NOTIFY] {action.name} executed")
        else:  # high
            # Simulate human decision
            decision, reviewer = True, "human"
            print(f"  [HUMAN APPROVAL] {action.name}: APPROVED")

        self.audit.append({"action": action.name, "risk": action.risk,
            "approved": decision, "reviewer": reviewer})
        return decision

gate = ApprovalGate()

actions = [
    AgentAction("run_tests", "Execute test suite", "low"),
    AgentAction("deploy_staging", "Deploy to staging env", "medium"),
    AgentAction("deploy_production", "Deploy to production", "high"),
]

for action in actions:
    approved = gate.check(action)
    if approved:
        print(f"  Executing: {action.name}")
    else:
        print(f"  BLOCKED: {action.name}")

print(f"\nAudit: {gate.audit}")
```

**Key Takeaway:** Risk classification + policy mapping creates consistent, auditable approval workflows.

---

## Challenge 4 (Level 3): Peer-to-Peer Writer-Editor Loop

**Problem:**
Build a peer-to-peer system where a writer and editor iterate until the editor approves (score >= 8). Max 3 rounds.

## Solution

```python
import openai
import json
from dotenv import load_dotenv

load_dotenv()
client = openai.OpenAI()

def llm(system: str, prompt: str) -> str:
    r = client.chat.completions.create(model="gpt-4o-mini", temperature=0.3,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": prompt}])
    return r.choices[0].message.content

def writer(task: str, feedback: str = "") -> str:
    prompt = f"Write about: {task}"
    if feedback:
        prompt += f"\n\nEditor feedback to address:\n{feedback}"
    return llm("You are a technical writer. Write 100-150 words. Be clear and specific.", prompt)

def editor(draft: str) -> tuple[int, str]:
    review = client.chat.completions.create(
        model="gpt-4o-mini", temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": 'Rate 1-10. Return: {"score": N, "feedback": "specific feedback", "approved": true/false}'},
            {"role": "user", "content": f"Review:\n{draft}"}
        ]
    )
    result = json.loads(review.choices[0].message.content)
    return result.get("score", 5), result.get("feedback", ""), result.get("approved", False)

def peer_loop(task: str, max_rounds: int = 3):
    draft = writer(task)
    print(f"[Writer] Draft: {draft[:100]}...")

    for round_num in range(1, max_rounds + 1):
        score, feedback, approved = editor(draft)
        print(f"[Editor R{round_num}] Score: {score}/10")

        if approved or score >= 8:
            print(f"APPROVED after {round_num} round(s)")
            return draft

        print(f"  Feedback: {feedback[:80]}...")
        draft = writer(task, feedback)
        print(f"[Writer R{round_num}] Revised: {draft[:100]}...")

    print("Max rounds reached")
    return draft

peer_loop("Explain containerization vs virtual machines for a junior developer")
```

**Key Takeaway:** Peer-to-peer loops are ideal for quality-focused iteration between a creator and reviewer.
