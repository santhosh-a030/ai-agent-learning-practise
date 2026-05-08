# Practice Scenarios: AI Agentic Development -- Phase 4 (Multi-Agent Systems)

## Scenario 1: Supervisor-Based Code Review Team

**Context:** A development team needs an automated code review system with specialized reviewers.

**Your Task:**
Build a supervisor agent that coordinates three specialist worker agents:
- **Security Reviewer**: Checks for vulnerabilities (SQL injection, eval, hardcoded secrets)
- **Performance Reviewer**: Checks for inefficiencies (N+1 queries, unnecessary loops)
- **Style Reviewer**: Checks for code style and readability

**Requirements:**
- Supervisor creates a plan assigning code sections to reviewers
- Workers execute independently and return findings
- Supervisor synthesizes all reviews into a final report
- Test with a sample Python file containing intentional issues

---

## Solution

```python
import openai
import json
from dotenv import load_dotenv

load_dotenv()
client = openai.OpenAI()

SAMPLE_CODE = '''
import os

def get_user(user_id):
    query = f"SELECT * FROM users WHERE id = {user_id}"
    result = db.execute(query)
    password = result['password']
    print(f"User password: {password}")
    return result

def process_items(items):
    results = []
    for item in items:
        for i in range(len(items)):
            if items[i]['id'] == item['related_id']:
                results.append(items[i])
    return results

API_KEY = "sk-1234567890abcdef"
'''

class Worker:
    def __init__(self, name, focus, system_prompt):
        self.name = name
        self.focus = focus
        self.system_prompt = system_prompt

    def review(self, code: str) -> str:
        response = client.chat.completions.create(
            model="gpt-4o-mini", temperature=0,
            messages=[
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": f"Review this code:\n```python\n{code}\n```"}
            ]
        )
        return response.choices[0].message.content

workers = [
    Worker("Security", "security vulnerabilities",
        "You are a security expert. Find: SQL injection, hardcoded secrets, unsafe functions (eval, exec), data exposure. List each issue with line reference and severity (CRITICAL/HIGH/MEDIUM)."),
    Worker("Performance", "performance issues",
        "You are a performance engineer. Find: O(n^2) algorithms, unnecessary iterations, N+1 query patterns, memory waste. List each issue with severity."),
    Worker("Style", "code style",
        "You are a code style reviewer. Check: naming conventions, function length, missing type hints, print statements in production code. List issues."),
]

def run_supervisor(code: str):
    print("SUPERVISOR: Starting code review")
    print("=" * 60)

    # Assign reviews
    results = {}
    for worker in workers:
        print(f"\n[{worker.name}] Reviewing...")
        results[worker.name] = worker.review(code)
        print(f"  Done: {results[worker.name][:100]}...")

    # Synthesize
    all_reviews = "\n\n".join(f"## {name} Review:\n{text}" for name, text in results.items())
    response = client.chat.completions.create(
        model="gpt-4o-mini", temperature=0,
        messages=[
            {"role": "system", "content": "Synthesize code reviews into a unified report. Group by severity. Include all findings."},
            {"role": "user", "content": f"Reviews:\n{all_reviews}"}
        ]
    )
    print(f"\n{'='*60}\nFINAL REVIEW REPORT:\n{'='*60}")
    print(response.choices[0].message.content)

run_supervisor(SAMPLE_CODE)
```

---

## Scenario 2: Event-Driven Agent Pipeline

**Context:** Build a content pipeline where agents react to events rather than being called directly.

**Your Task:**
Create an event-driven system with a publish/subscribe event bus:
- Events: `topic_assigned`, `research_done`, `draft_ready`, `approved`
- Researcher subscribes to `topic_assigned`, publishes `research_done`
- Writer subscribes to `research_done`, publishes `draft_ready`
- Editor subscribes to `draft_ready`, publishes `approved` or re-triggers writer

**Requirements:**
- Agents only know about events, not each other (decoupled)
- Event bus logs all events with timestamps
- Handle the editor revision loop (max 2 rounds)
- Print the full event trace at the end

---

## Solution

```python
import openai
import json
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()
client = openai.OpenAI()

class EventBus:
    def __init__(self):
        self.subscribers = {}
        self.log = []

    def subscribe(self, event_type: str, handler):
        self.subscribers.setdefault(event_type, []).append(handler)

    def publish(self, event_type: str, data: dict):
        self.log.append({"event": event_type, "time": datetime.now().isoformat(), "data_preview": str(data)[:80]})
        print(f"  [EVENT] {event_type}")
        for handler in self.subscribers.get(event_type, []):
            handler(data)

    def print_trace(self):
        print(f"\n{'='*60}\nEVENT TRACE ({len(self.log)} events)")
        for e in self.log:
            print(f"  {e['time'][-8:]}: {e['event']} - {e['data_preview']}")

bus = EventBus()
revision_count = 0

def llm_call(system: str, user: str) -> str:
    response = client.chat.completions.create(
        model="gpt-4o-mini", temperature=0.3,
        messages=[{"role": "system", "content": system}, {"role": "user", "content": user}]
    )
    return response.choices[0].message.content

def on_topic_assigned(data):
    print(f"  [Researcher] Working on: {data['topic']}")
    research = llm_call("You are a researcher. Provide 3 key facts.", f"Research: {data['topic']}")
    bus.publish("research_done", {"topic": data["topic"], "research": research})

def on_research_done(data):
    print(f"  [Writer] Drafting from research...")
    revision = data.get("revision_feedback", "")
    prompt = f"Write 150 words about: {data['topic']}\nResearch: {data['research']}"
    if revision:
        prompt += f"\nRevision feedback: {revision}"
    draft = llm_call("You are a concise technical writer.", prompt)
    bus.publish("draft_ready", {**data, "draft": draft})

def on_draft_ready(data):
    global revision_count
    print(f"  [Editor] Reviewing draft...")
    review = llm_call(
        "Rate this draft 1-10 on clarity and accuracy. If >= 8, say APPROVED. Otherwise give feedback.",
        f"Draft:\n{data['draft']}"
    )
    if "APPROVED" in review.upper() or revision_count >= 2:
        bus.publish("approved", {"draft": data["draft"], "review": review})
    else:
        revision_count += 1
        print(f"  [Editor] Revision needed (round {revision_count})")
        bus.publish("research_done", {**data, "revision_feedback": review})

def on_approved(data):
    print(f"\n  [Publisher] FINAL OUTPUT:\n{data['draft'][:300]}")

bus.subscribe("topic_assigned", on_topic_assigned)
bus.subscribe("research_done", on_research_done)
bus.subscribe("draft_ready", on_draft_ready)
bus.subscribe("approved", on_approved)

print("Starting pipeline...")
bus.publish("topic_assigned", {"topic": "Why Rust is gaining popularity for backend development"})
bus.print_trace()
```

---

## Scenario 3: Human-in-the-Loop Deployment Agent

**Context:** Build an agent that deploys code with human approval gates for risky operations.

**Your Task:**
Create a deployment agent with HITL that:
1. Runs tests (auto-approved)
2. Deploys to staging (auto-approved with notification)
3. Runs smoke tests (auto-approved)
4. Deploys to production (requires human approval)
5. Sends notification (auto-approved)

**Requirements:**
- Risk classification: LOW (auto), MEDIUM (notify), HIGH (approve), CRITICAL (approve)
- Simulate human input using a pre-defined approval policy
- Full audit trail of all actions and decisions
- If production deploy is rejected, stop the pipeline

---

## Solution

```python
from enum import Enum
from dataclasses import dataclass, field
from datetime import datetime

class Risk(Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"

@dataclass
class Action:
    name: str
    risk: Risk
    description: str

RISK_POLICIES = {
    Risk.LOW: "auto_approve",
    Risk.MEDIUM: "approve_with_notify",
    Risk.HIGH: "require_approval",
    Risk.CRITICAL: "require_approval",
}

# Pre-defined human decisions (simulated)
HUMAN_DECISIONS = {"deploy_production": True, "rollback": True}

audit_log = []

def request_approval(action: Action) -> bool:
    policy = RISK_POLICIES[action.risk]
    timestamp = datetime.now().isoformat()

    if policy == "auto_approve":
        decision = True
        reviewer = "auto"
    elif policy == "approve_with_notify":
        decision = True
        reviewer = "auto (notified)"
        print(f"    [NOTIFY] {action.name} executed (risk: {action.risk.value})")
    else:
        decision = HUMAN_DECISIONS.get(action.name, False)
        reviewer = "human"
        print(f"    [APPROVAL {'GRANTED' if decision else 'DENIED'}] {action.name} (risk: {action.risk.value})")

    audit_log.append({
        "action": action.name, "risk": action.risk.value,
        "decision": "approved" if decision else "rejected",
        "reviewer": reviewer, "time": timestamp
    })
    return decision

def run_deploy_pipeline(version: str):
    print(f"\nDeployment Pipeline: v{version}")
    print("=" * 50)

    steps = [
        Action("run_tests", Risk.LOW, "Run test suite"),
        Action("deploy_staging", Risk.MEDIUM, "Deploy to staging"),
        Action("smoke_tests", Risk.LOW, "Run smoke tests on staging"),
        Action("deploy_production", Risk.CRITICAL, "Deploy to production"),
        Action("send_notification", Risk.LOW, "Notify team of deployment"),
    ]

    for step in steps:
        print(f"\n  Step: {step.name} ({step.risk.value} risk)")
        approved = request_approval(step)

        if not approved:
            print(f"\n  PIPELINE STOPPED at {step.name}")
            break

        # Simulate execution
        print(f"    Executing {step.name}... Done")

    print(f"\n{'='*50}\nAUDIT LOG:")
    for entry in audit_log:
        status = "APPROVED" if entry["decision"] == "approved" else "REJECTED"
        print(f"  [{status}] {entry['action']} (risk: {entry['risk']}, reviewer: {entry['reviewer']})")

run_deploy_pipeline("2.3.1")
```
