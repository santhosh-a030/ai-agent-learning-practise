# 01: Multi-Agent Architectures

## Overview

Multi-agent systems use multiple specialized agents working together to accomplish tasks that are too complex for a single agent. Just as companies organize into teams with different roles, multi-agent architectures organize AI agents into structures that enable collaboration, specialization, and scalability. This topic covers the major architectural patterns: supervisor, hierarchical, peer-to-peer, and swarm-based systems.

## Key Concepts

- **Supervisor Pattern**: A central agent coordinates and delegates to worker agents
- **Hierarchical Pattern**: Multiple levels of management (supervisor → sub-supervisors → workers)
- **Peer-to-Peer Pattern**: Agents communicate directly without central coordination
- **Swarm Pattern**: Many simple agents collectively solve complex problems
- **Specialization**: Each agent focuses on what it does best
- **Orchestration vs Choreography**: Central control vs distributed decision-making

## Explanation

### Why Multi-Agent?

Single agents struggle with:
- **Complex tasks** requiring diverse expertise
- **Long-running workflows** that exceed context limits
- **Parallel processing** of independent subtasks
- **Error isolation** -- one failure shouldn't crash everything

### Architecture Patterns

#### 1. Supervisor Pattern

```
                    ┌──────────────┐
                    │  Supervisor   │
                    │  Agent        │
                    └──────┬───────┘
                    ┌──────┼───────┐
                    ▼      ▼       ▼
              ┌──────┐ ┌──────┐ ┌──────┐
              │Worker│ │Worker│ │Worker│
              │  A   │ │  B   │ │  C   │
              └──────┘ └──────┘ └──────┘
```

The supervisor:
- Receives the task
- Decides which worker(s) to assign it to
- Collects results
- Decides if more work is needed
- Produces the final answer

**Best for**: Tasks with clear subtask boundaries, moderate complexity.

#### 2. Hierarchical Pattern

```
                    ┌──────────────┐
                    │   Director    │
                    └──────┬───────┘
              ┌────────────┼────────────┐
              ▼            ▼            ▼
        ┌──────────┐ ┌──────────┐ ┌──────────┐
        │Team Lead │ │Team Lead │ │Team Lead │
        │Research  │ │Writing   │ │Review    │
        └────┬─────┘ └────┬─────┘ └────┬─────┘
          ┌──┼──┐      ┌──┼──┐         │
          ▼  ▼  ▼      ▼  ▼  ▼         ▼
         [R1][R2][R3] [W1][W2][W3]    [Rev1]
```

**Best for**: Large, complex projects with natural team divisions.

#### 3. Peer-to-Peer Pattern

```
        ┌──────┐ ←──→ ┌──────┐
        │Agent │       │Agent │
        │  A   │       │  B   │
        └──┬───┘       └──┬───┘
           │    ↖     ↗   │
           │     ┌──────┐ │
           └────→│Agent │←┘
                 │  C   │
                 └──────┘
```

Agents communicate directly, passing tasks and results without central control.

**Best for**: Collaborative tasks where agents iterate on each other's work (e.g., writer + editor loop).

#### 4. Swarm Pattern

```
        [A] [A] [A] [A]
        [A] [A] [A] [A]     Simple agents with
        [A] [A] [A] [A]     simple rules produce
        [A] [A] [A] [A]     complex behavior
```

Many identical (or similar) agents work in parallel with minimal coordination.

**Best for**: Embarrassingly parallel tasks, search/exploration, data processing.

### Pattern Comparison

| Pattern | Coordination | Scalability | Complexity | Fault Tolerance |
|---------|-------------|-------------|------------|-----------------|
| Supervisor | Central | Medium | Low-Medium | Single point of failure |
| Hierarchical | Multi-level | High | High | Moderate |
| Peer-to-Peer | Distributed | Medium | Medium | High |
| Swarm | Minimal | Very High | Low | Very High |

## Example

```python
import openai
import json
import asyncio
from dotenv import load_dotenv

load_dotenv()

client = openai.OpenAI()

# ============================================================
# Pattern 1: Supervisor Architecture
# ============================================================

class WorkerAgent:
    """A specialized worker agent."""

    def __init__(self, name: str, specialty: str, system_prompt: str):
        self.name = name
        self.specialty = specialty
        self.system_prompt = system_prompt

    def execute(self, task: str, context: str = "") -> str:
        prompt = task
        if context:
            prompt = f"{task}\n\nContext from previous work:\n{context}"

        response = client.chat.completions.create(
            model="gpt-4o-mini",
            temperature=0.3,
            messages=[
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": prompt}
            ]
        )
        return response.choices[0].message.content


class SupervisorAgent:
    """Supervisor that coordinates worker agents."""

    def __init__(self, workers: list[WorkerAgent]):
        self.workers = {w.name: w for w in workers}
        self.work_log = []

    def plan(self, task: str) -> list:
        """Create a work plan: which workers do what, in what order."""
        worker_descriptions = "\n".join(
            f"- {w.name} ({w.specialty})" for w in self.workers.values()
        )

        response = client.chat.completions.create(
            model="gpt-4o-mini",
            temperature=0,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": f"""You are a project supervisor. Create a work plan by assigning tasks to available workers.

Available workers:
{worker_descriptions}

Return JSON:
{{
    "assignments": [
        {{"worker": "worker_name", "task": "specific task description", "depends_on": []}},
        ...
    ],
    "final_synthesis_needed": true/false
}}

Rules:
- Assign tasks that match each worker's specialty
- Specify dependencies between tasks
- Keep tasks focused and specific"""},
                {"role": "user", "content": f"Create a plan for: {task}"}
            ]
        )
        return json.loads(response.choices[0].message.content)

    def execute_plan(self, task: str) -> str:
        """Plan and execute the full workflow."""
        print(f"\n{'='*60}")
        print(f"SUPERVISOR: Received task: {task}")
        print(f"{'='*60}")

        # Create plan
        plan = self.plan(task)
        print(f"\nPlan ({len(plan['assignments'])} assignments):")
        for a in plan["assignments"]:
            deps = f" (after: {a['depends_on']})" if a["depends_on"] else ""
            print(f"  [{a['worker']}] {a['task']}{deps}")

        # Execute assignments
        results = {}
        for assignment in plan["assignments"]:
            worker_name = assignment["worker"]
            worker_task = assignment["task"]

            # Gather context from dependencies
            context = ""
            for dep in assignment.get("depends_on", []):
                if dep in results:
                    context += f"\n{dep}'s output: {results[dep]}"

            print(f"\n  Executing: [{worker_name}] {worker_task[:60]}...")

            worker = self.workers.get(worker_name)
            if worker:
                result = worker.execute(worker_task, context)
                results[worker_name] = result
                self.work_log.append({
                    "worker": worker_name,
                    "task": worker_task,
                    "result_preview": result[:100]
                })
                print(f"  Done: {result[:150]}...")
            else:
                print(f"  ERROR: Worker '{worker_name}' not found!")
                results[worker_name] = "Worker not available"

        # Final synthesis
        if plan.get("final_synthesis_needed", True):
            print(f"\n  SUPERVISOR: Synthesizing final output...")
            all_results = "\n\n".join(
                f"## {name}'s contribution:\n{text}" for name, text in results.items()
            )
            synthesis = client.chat.completions.create(
                model="gpt-4o-mini",
                temperature=0.3,
                messages=[
                    {"role": "system", "content": "Synthesize these contributions into a cohesive, well-structured final output. Maintain all key information."},
                    {"role": "user", "content": f"Original task: {task}\n\nContributions:\n{all_results}"}
                ]
            )
            final = synthesis.choices[0].message.content
        else:
            final = results[plan["assignments"][-1]["worker"]]

        print(f"\n{'='*60}")
        print("FINAL OUTPUT:")
        print(f"{'='*60}")
        print(final)
        return final


# ============================================================
# Pattern 2: Peer-to-Peer (Writer-Editor Loop)
# ============================================================

class PeerAgent:
    """An agent that can communicate with peers."""

    def __init__(self, name: str, system_prompt: str):
        self.name = name
        self.system_prompt = system_prompt

    def process(self, input_text: str, feedback: str = "") -> str:
        prompt = input_text
        if feedback:
            prompt = f"{input_text}\n\nFeedback from peer:\n{feedback}"

        response = client.chat.completions.create(
            model="gpt-4o-mini",
            temperature=0.3,
            messages=[
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": prompt}
            ]
        )
        return response.choices[0].message.content


def peer_to_peer_loop(task: str, max_rounds: int = 3):
    """Writer and editor iterate until quality is sufficient."""
    writer = PeerAgent(
        "Writer",
        "You are a skilled technical writer. Write or revise content based on the task and any feedback provided."
    )
    editor = PeerAgent(
        "Editor",
        """You are a strict editor. Review the content and provide feedback.
Rate quality 1-10. If score >= 8, respond with 'APPROVED: ' followed by the final version.
Otherwise, provide specific improvement suggestions."""
    )

    print(f"\nPeer-to-Peer: {task}")
    print("=" * 60)

    # Writer creates first draft
    draft = writer.process(task)
    print(f"\n[Writer] Draft created ({len(draft)} chars)")

    for round_num in range(1, max_rounds + 1):
        print(f"\n--- Round {round_num} ---")

        # Editor reviews
        review = editor.process(f"Review this content written for the task: '{task}'\n\nContent:\n{draft}")
        print(f"[Editor] {review[:200]}...")

        if "APPROVED" in review:
            print(f"\n[APPROVED after {round_num} round(s)]")
            # Extract approved version
            approved = review.split("APPROVED:")[-1].strip() if "APPROVED:" in review else draft
            return approved

        # Writer revises based on feedback
        draft = writer.process(f"Revise this content for the task: '{task}'\n\nCurrent version:\n{draft}", review)
        print(f"[Writer] Revised ({len(draft)} chars)")

    print(f"\n[Max rounds reached, returning last version]")
    return draft


# ============================================================
# Run Examples
# ============================================================

if __name__ == "__main__":
    # --- Supervisor Pattern ---
    print("\n" + "=" * 60)
    print("PATTERN 1: SUPERVISOR")
    print("=" * 60)

    workers = [
        WorkerAgent(
            "Researcher", "market research and data analysis",
            "You are a market research analyst. Provide detailed, data-driven analysis with specific numbers and trends."
        ),
        WorkerAgent(
            "Strategist", "business strategy and recommendations",
            "You are a business strategist. Create actionable strategies based on research data. Be specific and practical."
        ),
        WorkerAgent(
            "Writer", "report writing and communication",
            "You are a professional report writer. Create clear, well-structured documents from raw analysis and strategy inputs."
        ),
    ]

    supervisor = SupervisorAgent(workers)
    supervisor.execute_plan(
        "Analyze the opportunity for a SaaS company to add AI features to their product. "
        "Consider market trends, competitive landscape, and provide a go-to-market strategy."
    )

    # --- Peer-to-Peer Pattern ---
    print("\n\n" + "=" * 60)
    print("PATTERN 2: PEER-TO-PEER")
    print("=" * 60)

    peer_to_peer_loop(
        "Write a concise explanation of microservices architecture for a technical blog. "
        "Target audience: developers with 2-3 years experience."
    )
```

## Exercise

### Build a Software Development Team

Create a multi-agent system that simulates a software development team:

1. **Agents (Supervisor Pattern):**
   - **Project Manager** (Supervisor): Receives requirements, creates plan, coordinates team
   - **Architect**: Designs system architecture and data models
   - **Developer**: Writes code based on architecture
   - **Tester**: Writes test cases and reviews code quality
   - **Tech Writer**: Creates documentation

2. **Workflow:**
   ```
   Requirements → PM (plan) → Architect → Developer → Tester
                                                        ↓
                                              Pass? → Tech Writer → Done
                                              Fail? → Developer (fix) → Tester (retest)
   ```

3. **Test with:** "Build a REST API for a todo list application with user authentication"

4. **Requirements:**
   - Each agent should produce concrete output (actual code, test cases, docs)
   - The tester agent should actually evaluate the code (check for issues)
   - Include a feedback loop between tester and developer (max 2 rounds)
   - Track and display the full workflow trace

5. **Bonus:** Implement it using both Supervisor and Hierarchical patterns and compare

<details>
<summary>Hint</summary>
The Project Manager should create a plan with specific deliverables for each agent. Pass the architect's design to the developer as context. The tester should have criteria to evaluate (error handling, edge cases, security) and return a pass/fail with specific issues. Use a while loop for the developer-tester feedback cycle with a counter to limit iterations.
</details>

## What's Next

Now that you understand multi-agent architectures, the next topic covers how agents communicate -- message passing, shared state, and handoff protocols.
