# Quiz: AI Agentic Development -- Phase 4 (Multi-Agent Systems)

## Q1: What are the four multi-agent architecture patterns?

1. **Supervisor**: Central agent coordinates worker agents. Simple to implement, single point of failure.
2. **Hierarchical**: Multiple levels of supervision (director → team leads → workers). Scales to large teams.
3. **Peer-to-Peer**: Agents communicate directly without central control. Good for collaborative iteration (writer ↔ editor).
4. **Swarm**: Many simple agents with minimal coordination. Good for parallel, independent tasks.

---

## Q2: When should you use a supervisor pattern vs peer-to-peer?

**Supervisor**: When tasks have clear subtask boundaries and need centralized coordination. Example: a project where research, writing, and review are distinct phases. The supervisor assigns, collects, and synthesizes.

**Peer-to-Peer**: When agents need to iterate on each other's work. Example: a writer and editor going back and forth until quality is met. No central authority -- they communicate directly.

Rule of thumb: If the workflow is "assign and collect," use supervisor. If it's "collaborate and iterate," use peer-to-peer.

---

## Q3: What are the three communication patterns for multi-agent systems?

1. **Message Passing**: Agents send structured messages directly to each other. Clear tracing, but needs routing logic.

2. **Shared State (Blackboard)**: All agents read/write a common state object. Simple, but potential conflicts when two agents write simultaneously.

3. **Event-Driven (Pub/Sub)**: Agents publish events and subscribe to event types. Highly decoupled -- agents don't know about each other, only about events.

Each has trade-offs: message passing is explicit, shared state is simple, event-driven is most decoupled.

---

## Q4: What is the difference between a handoff and a message?

**Message**: Agent A sends information to Agent B, but Agent A remains active and in control. It's a data exchange.

**Handoff**: Agent A completely transfers control to Agent B. Agent A is no longer active in the conversation. Agent B takes over with the full context.

Think of it as: a message is like sending an email (you stay at your desk). A handoff is like tagging a teammate into a meeting (you leave, they take over).

---

## Q5: What are the four strategies for handling errors in agent communication?

From shared state and message passing patterns:

1. **Retry**: Re-send the message or re-execute the failed step
2. **Fallback**: Use an alternative agent or method
3. **Skip**: Continue the pipeline without the failed agent's contribution
4. **Re-plan**: Ask the supervisor/planner to create a new approach

For event-driven: add a `dead_letter_queue` for events that no subscriber could handle.

---

## Q6: What is an approval gate in Human-in-the-Loop design?

An approval gate is a point in the agent workflow where execution **pauses** and waits for human review:

```
Agent works → Decision point → PAUSE → Human reviews → Approve/Reject → Agent continues or stops
```

Approval gates are triggered by:
- Risk level (critical actions always need approval)
- Confidence threshold (agent is < 70% confident)
- Policy rules (production deployments always need approval)
- Dollar thresholds (actions above $100 need approval)

---

## Q7: Explain the confidence-based escalation model.

The agent assesses its own confidence and acts accordingly:

| Confidence | Action |
|-----------|--------|
| > 90% | Execute automatically |
| 70-90% | Execute but notify human |
| 50-70% | Draft response, require human approval |
| < 50% | Escalate entirely to human |

This creates a smooth spectrum between full autonomy and full human control. As the agent proves reliable, you can lower the thresholds (progressive autonomy).

---

## Q8: What should an audit trail for a HITL agent include?

Every entry should record:
- **What**: Action type and description
- **When**: Timestamp
- **Who**: Which agent proposed it, which human reviewed it
- **Risk**: Risk classification of the action
- **Decision**: Approved, rejected, or modified
- **Feedback**: Human's comments (if any)
- **Result**: What happened after the action was taken

This is essential for: compliance, debugging, trust-building, and improving the agent over time.

---

## Q9: Compare shared state vs message passing for a 4-agent team.

**Shared State (Blackboard):**
```python
state = {"research": None, "draft": None, "review": None, "status": "started"}
# All agents read/write this dict
```
- Pros: Simple, all agents see everything, easy to debug
- Cons: Write conflicts, agents may overwrite each other, no access control
- Best for: Small teams, sequential workflows

**Message Passing:**
```python
bus.send(Message(from="researcher", to="writer", content=research_data))
```
- Pros: Explicit communication, easy to trace who sent what, decoupled
- Cons: More complex, needs a router/bus, messages can be lost
- Best for: Larger teams, parallel workflows, when you need accountability

---

## Q10: What is progressive autonomy and how would you implement it?

Progressive autonomy means the agent starts with heavy human oversight and gradually gains more independence as trust is established.

**Implementation:**
```
Week 1: ALL actions require approval → Track approval rate
Week 2: If approval rate > 95%, auto-approve LOW risk actions
Week 4: If still > 95%, auto-approve MEDIUM risk actions
Week 8: Only CRITICAL actions need approval
```

Track metrics: approval rate, false positive blocks, error rate. If error rate increases, dial back autonomy. Store these thresholds in configuration, not hardcoded, so they can be adjusted.
