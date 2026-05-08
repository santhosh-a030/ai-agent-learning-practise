# 03: Human-in-the-Loop

## Overview

Human-in-the-Loop (HITL) is the practice of integrating human oversight, approval, and input into agent workflows. Even the most capable agents need human involvement for high-stakes decisions, ambiguous situations, and quality assurance. This topic covers when to involve humans, how to design approval gates, escalation policies, and interactive agent workflows that balance autonomy with oversight.

## Key Concepts

- **Approval Gates**: Points where the agent pauses and waits for human approval
- **Escalation Policies**: Rules for when an agent should hand off to a human
- **Confidence Thresholds**: Agent requests human help when its confidence is low
- **Interactive Mode**: Agent and human collaborate in real-time
- **Audit Trail**: Complete record of agent actions and human decisions
- **Progressive Autonomy**: Start with more oversight, reduce as trust builds

## Explanation

### The Autonomy-Oversight Spectrum

```
Full Human Control                              Full Autonomy
    │                                                │
    ▼                                                ▼
[Human does]  [Agent drafts,]  [Agent acts,]  [Agent acts]
[everything]  [human approves] [human monitors] [independently]

              ◄─── Most production agents are here ───►
```

### When to Require Human Approval

| Situation | Example | Why |
|-----------|---------|-----|
| Irreversible actions | Deleting data, sending emails | Can't undo |
| High financial impact | Processing refunds, placing orders | Money at stake |
| Ambiguous intent | Unclear user request | Risk of wrong action |
| Low confidence | Agent isn't sure of its answer | Prevent errors |
| Sensitive data | Accessing PII, health records | Privacy/compliance |
| Novel situations | Task outside training distribution | Safety |

### HITL Patterns

#### Pattern 1: Approval Gate

```
Agent works → Reaches decision point → PAUSE
                                        ↓
                                   Human reviews
                                        ↓
                              Approve / Reject / Modify
                                        ↓
                                Agent continues
```

#### Pattern 2: Confidence-Based Escalation

```
Agent processes request
    ↓
Confidence > 90%? → Yes → Execute automatically
    ↓ No
Confidence > 70%? → Yes → Execute with notification to human
    ↓ No
Confidence > 50%? → Yes → Draft response, require human approval
    ↓ No
Escalate to human entirely
```

#### Pattern 3: Progressive Autonomy

```
Week 1: All agent actions require approval
Week 2: Low-risk actions auto-approved, high-risk still need approval
Week 4: Only financial and destructive actions need approval
Week 8: Agent operates independently, human reviews audit log weekly
```

### Designing Approval Workflows

Key design decisions:
1. **What needs approval?** -- Define clear categories
2. **Who approves?** -- Role-based (manager, domain expert, any team member)
3. **How long to wait?** -- Timeout policies (escalate if no response in X minutes)
4. **What if rejected?** -- Agent retries, asks for clarification, or escalates
5. **Audit trail** -- Log every decision for review

## Example

```python
import openai
import json
from datetime import datetime
from enum import Enum
from dataclasses import dataclass, field
from dotenv import load_dotenv

load_dotenv()

client = openai.OpenAI()

# ============================================================
# HITL Infrastructure
# ============================================================

class RiskLevel(Enum):
    LOW = "low"           # Auto-approve
    MEDIUM = "medium"     # Notify human, proceed
    HIGH = "high"         # Require human approval
    CRITICAL = "critical" # Require senior approval

@dataclass
class AgentAction:
    """Represents an action the agent wants to take."""
    action_type: str          # "search", "send_email", "delete", "purchase"
    description: str
    parameters: dict
    risk_level: RiskLevel
    confidence: float         # 0.0 to 1.0
    reasoning: str
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())

@dataclass
class HumanDecision:
    """Human's response to an approval request."""
    approved: bool
    modified_action: dict = None  # If human wants to modify the action
    feedback: str = ""
    reviewer: str = "human"

class ApprovalGate:
    """Manages human approval for agent actions."""

    def __init__(self, auto_approve_threshold: float = 0.9):
        self.auto_approve_threshold = auto_approve_threshold
        self.audit_log = []
        self.policies = {
            RiskLevel.LOW: "auto",      # Auto-approve
            RiskLevel.MEDIUM: "notify",  # Approve but notify
            RiskLevel.HIGH: "approve",   # Require approval
            RiskLevel.CRITICAL: "approve_senior",  # Require senior approval
        }

    def classify_risk(self, action: AgentAction) -> RiskLevel:
        """Classify the risk level of an action."""
        high_risk_actions = {"delete", "send_email", "purchase", "modify_user", "deploy"}
        critical_actions = {"delete_account", "process_refund", "deploy_production"}

        if action.action_type in critical_actions:
            return RiskLevel.CRITICAL
        elif action.action_type in high_risk_actions:
            return RiskLevel.HIGH
        elif action.confidence < 0.7:
            return RiskLevel.MEDIUM
        else:
            return RiskLevel.LOW

    def request_approval(self, action: AgentAction) -> HumanDecision:
        """Request human approval for an action."""
        risk = self.classify_risk(action)
        policy = self.policies[risk]

        print(f"\n  [APPROVAL] Action: {action.action_type}")
        print(f"  [APPROVAL] Risk: {risk.value} | Confidence: {action.confidence:.0%}")
        print(f"  [APPROVAL] Description: {action.description}")
        print(f"  [APPROVAL] Policy: {policy}")

        if policy == "auto":
            decision = HumanDecision(approved=True, feedback="Auto-approved (low risk)")
            print(f"  [APPROVAL] AUTO-APPROVED")

        elif policy == "notify":
            decision = HumanDecision(approved=True, feedback="Approved with notification")
            print(f"  [APPROVAL] APPROVED (human notified)")

        else:
            # Simulate human decision (in production, this would be an API call or UI prompt)
            print(f"\n  ┌──────────────────────────────────────┐")
            print(f"  │  HUMAN APPROVAL REQUIRED              │")
            print(f"  │                                        │")
            print(f"  │  Action: {action.action_type:<28}│")
            print(f"  │  Risk:   {risk.value:<28}│")
            print(f"  │  Reason: {action.reasoning[:28]:<28}│")
            print(f"  │                                        │")
            print(f"  │  [Simulating: APPROVED]                │")
            print(f"  └──────────────────────────────────────┘")

            decision = HumanDecision(
                approved=True,
                feedback="Reviewed and approved by human",
                reviewer="senior_reviewer" if policy == "approve_senior" else "reviewer"
            )

        # Log the decision
        self.audit_log.append({
            "action": action.action_type,
            "risk": risk.value,
            "description": action.description,
            "confidence": action.confidence,
            "policy": policy,
            "decision": "approved" if decision.approved else "rejected",
            "reviewer": decision.reviewer,
            "feedback": decision.feedback,
            "timestamp": datetime.now().isoformat()
        })

        return decision


# ============================================================
# Agent with HITL
# ============================================================

class HITLAgent:
    """Agent that requests human approval for risky actions."""

    def __init__(self, name: str, system_prompt: str, tools: list, tool_handlers: dict):
        self.name = name
        self.system_prompt = system_prompt
        self.tools = tools
        self.tool_handlers = tool_handlers
        self.gate = ApprovalGate()
        self.action_history = []

    def assess_confidence(self, action_type: str, context: str) -> float:
        """Use LLM to assess confidence in the planned action."""
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            temperature=0,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": "Assess your confidence (0.0-1.0) in this action being correct. Return JSON: {\"confidence\": 0.X, \"reasoning\": \"...\"}"},
                {"role": "user", "content": f"Action: {action_type}\nContext: {context}"}
            ]
        )
        result = json.loads(response.choices[0].message.content)
        return result.get("confidence", 0.5), result.get("reasoning", "")

    def run(self, user_request: str, max_steps: int = 5):
        """Run the agent with human-in-the-loop."""
        print(f"\n{'='*60}")
        print(f"Agent: {self.name}")
        print(f"Request: {user_request}")
        print(f"{'='*60}")

        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_request}
        ]

        for step in range(max_steps):
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=messages,
                tools=self.tools,
                temperature=0,
            )

            message = response.choices[0].message
            messages.append(message)

            if not message.tool_calls:
                print(f"\n[Agent] {message.content}")
                return message.content

            for tool_call in message.tool_calls:
                func_name = tool_call.function.name
                func_args = json.loads(tool_call.function.arguments)

                # Assess confidence
                confidence, reasoning = self.assess_confidence(
                    func_name,
                    f"Args: {json.dumps(func_args)}, Request: {user_request}"
                )

                # Create action for approval
                action = AgentAction(
                    action_type=func_name,
                    description=f"{func_name}({json.dumps(func_args)})",
                    parameters=func_args,
                    risk_level=RiskLevel.LOW,  # Will be classified by gate
                    confidence=confidence,
                    reasoning=reasoning,
                )

                # Request approval
                decision = self.gate.request_approval(action)

                if decision.approved:
                    # Execute the tool
                    handler = self.tool_handlers.get(func_name)
                    if handler:
                        result = handler(**func_args)
                    else:
                        result = f"Unknown tool: {func_name}"

                    print(f"  [Executed] {func_name} → {str(result)[:100]}")
                else:
                    result = f"Action '{func_name}' was rejected by human reviewer. Feedback: {decision.feedback}"
                    print(f"  [Rejected] {func_name}: {decision.feedback}")

                self.action_history.append({
                    "action": func_name,
                    "approved": decision.approved,
                    "result": str(result)[:200]
                })

                messages.append({
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": str(result)
                })

        return "Max steps reached"

    def print_audit_log(self):
        """Print the full audit trail."""
        print(f"\n{'='*60}")
        print("AUDIT LOG")
        print(f"{'='*60}")
        for entry in self.gate.audit_log:
            status = "APPROVED" if entry["decision"] == "approved" else "REJECTED"
            print(f"  [{status}] {entry['action']} (risk: {entry['risk']}, confidence: {entry['confidence']:.0%})")
            print(f"    Reviewer: {entry['reviewer']} | {entry['feedback']}")


# ============================================================
# Usage Example
# ============================================================

def main():
    # Define tools
    tools = [
        {
            "type": "function",
            "function": {
                "name": "search_customer",
                "description": "Look up customer information by email",
                "parameters": {
                    "type": "object",
                    "properties": {"email": {"type": "string"}},
                    "required": ["email"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "process_refund",
                "description": "Process a refund for a customer (requires approval)",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "email": {"type": "string"},
                        "amount": {"type": "number"},
                        "reason": {"type": "string"}
                    },
                    "required": ["email", "amount", "reason"]
                }
            }
        },
        {
            "type": "function",
            "function": {
                "name": "send_email",
                "description": "Send an email to a customer",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "to": {"type": "string"},
                        "subject": {"type": "string"},
                        "body": {"type": "string"}
                    },
                    "required": ["to", "subject", "body"]
                }
            }
        }
    ]

    def search_customer(email: str) -> str:
        customers = {
            "alice@example.com": {"name": "Alice", "plan": "Pro", "balance": 25.00}
        }
        return json.dumps(customers.get(email, {"error": "Customer not found"}))

    def process_refund(email: str, amount: float, reason: str) -> str:
        return f"Refund of ${amount} processed for {email}. Reason: {reason}"

    def send_email(to: str, subject: str, body: str) -> str:
        return f"Email sent to {to}: {subject}"

    tool_handlers = {
        "search_customer": search_customer,
        "process_refund": process_refund,
        "send_email": send_email,
    }

    agent = HITLAgent(
        name="Customer Support Agent",
        system_prompt="""You are a customer support agent. Help customers with their requests.
For refunds, always look up the customer first and verify the amount.
For emails, draft a professional response.""",
        tools=tools,
        tool_handlers=tool_handlers,
    )

    # Test with a request that involves multiple risk levels
    agent.run(
        "Customer alice@example.com is requesting a refund of $25.00 because "
        "the product didn't work as expected. Process the refund and send them "
        "a confirmation email."
    )

    agent.print_audit_log()


if __name__ == "__main__":
    main()
```

## Exercise

### Build a Deployment Agent with HITL

Create an agent that manages software deployments with appropriate human oversight:

1. **Agent capabilities:**
   - `run_tests(branch: str)` -- Run test suite (LOW risk, auto-approve)
   - `build_artifact(branch: str)` -- Build the deployment artifact (LOW risk)
   - `deploy_staging(artifact: str)` -- Deploy to staging (MEDIUM risk, notify)
   - `run_integration_tests()` -- Run integration tests on staging (LOW risk)
   - `deploy_production(artifact: str)` -- Deploy to production (CRITICAL risk, require approval)
   - `rollback(environment: str)` -- Rollback a deployment (HIGH risk, require approval)
   - `notify_team(message: str)` -- Send notification (LOW risk)

2. **Workflow:**
   ```
   Tests → Build → Deploy Staging → Integration Tests → [HUMAN APPROVAL] → Deploy Prod → Notify
   ```

3. **Requirements:**
   - Each action must go through the approval gate
   - If tests fail, stop and notify human
   - Production deployment MUST require explicit human approval
   - If production deployment fails, auto-trigger rollback (but rollback also needs approval)
   - Complete audit trail of all actions and decisions
   - Support for the human to modify the action (e.g., change deployment target)

4. **Implement a simple CLI interface** for human approval:
   ```
   [APPROVAL REQUIRED] Deploy to production
   Environment: production
   Artifact: build-v2.3.1
   Approve? (y/n/m for modify):
   ```

<details>
<summary>Hint</summary>
Use `input()` for the CLI approval interface. Create a risk classification that maps each tool to a risk level. For the rollback trigger, check the tool result for failure indicators and automatically queue a rollback action. The audit trail should include timestamps, who approved what, and whether any actions were modified by the human.
</details>

## What's Next

With multi-agent systems complete, Phase 5 covers production-ready topics: RAG integration, evaluation, guardrails, deployment patterns, and the Model Context Protocol (MCP).
