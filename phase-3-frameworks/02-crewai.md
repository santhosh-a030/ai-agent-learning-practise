# 02: CrewAI

## Overview

CrewAI is a framework for building multi-agent systems where agents are modeled as team members with specific roles, goals, and backstories. Instead of defining graph nodes, you define "crew members" who collaborate to complete tasks. CrewAI handles the orchestration, delegation, and communication between agents automatically. It's particularly good for workflows that naturally map to team collaboration -- like research teams, content pipelines, or analysis workflows.

## Key Concepts

- **Agent**: An autonomous unit with a role, goal, backstory, and optional tools
- **Task**: A specific piece of work assigned to an agent with expected output
- **Crew**: A team of agents working together on a set of tasks
- **Process**: How the crew executes tasks (sequential, hierarchical, or parallel)
- **Delegation**: Agents can delegate subtasks to other agents
- **Memory**: Shared context across agents within a crew

## Explanation

### CrewAI Mental Model

Think of CrewAI like assembling a project team:

```
┌──────────────────────────────────────────┐
│              THE CREW                     │
│                                           │
│  Agent: Researcher                        │
│    Role: "Senior Research Analyst"        │
│    Goal: "Find accurate, relevant data"   │
│    Tools: [search, web_scrape]            │
│                                           │
│  Agent: Writer                            │
│    Role: "Technical Writer"               │
│    Goal: "Write clear, engaging content"  │
│    Tools: [write_file]                    │
│                                           │
│  Agent: Editor                            │
│    Role: "Senior Editor"                  │
│    Goal: "Ensure quality and accuracy"    │
│    Tools: [read_file]                     │
│                                           │
│  Process: Sequential                      │
│  Task 1 → Agent: Researcher              │
│  Task 2 → Agent: Writer (uses Task 1)    │
│  Task 3 → Agent: Editor (reviews Task 2) │
└──────────────────────────────────────────┘
```

### Process Types

**1. Sequential**: Tasks execute one after another. Each task can use the output of previous tasks.
```
[Task 1: Research] → [Task 2: Write] → [Task 3: Edit]
```

**2. Hierarchical**: A manager agent delegates tasks and coordinates:
```
         [Manager Agent]
        /       |        \
[Research]  [Write]   [Review]
```

**3. Parallel** (for independent tasks):
```
[Task A: Research Topic 1] ──┐
[Task B: Research Topic 2] ──┤→ [Task C: Combine and Report]
[Task C: Research Topic 3] ──┘
```

### Agent Design Principles

1. **Specific Roles**: "Senior Data Analyst" beats "Helper Agent"
2. **Clear Goals**: What does success look like for this agent?
3. **Rich Backstory**: Context that shapes how the agent approaches problems
4. **Right Tools**: Only give agents the tools they need
5. **Focused Tasks**: Each task should be a single, clear deliverable

### CrewAI vs Other Frameworks

| Feature | CrewAI | LangGraph | Plain Python |
|---------|--------|-----------|-------------|
| Abstraction | Role-based agents | Graph nodes | Functions |
| Collaboration | Built-in delegation | Manual via state | Manual |
| Learning curve | Low | Medium | None |
| Flexibility | Medium | High | Highest |
| Best for | Team workflows | Complex routing | Simple agents |

## Example

```python
# pip install crewai crewai-tools

from crewai import Agent, Task, Crew, Process
from crewai.tools import tool
from dotenv import load_dotenv

load_dotenv()

# ============================================================
# Step 1: Define Custom Tools
# ============================================================

@tool("Search Tool")
def search_tool(query: str) -> str:
    """Search for information on any topic. Returns relevant facts and data."""
    # Simulated search results
    knowledge = {
        "ai market size": "The global AI market is projected to reach $1.8 trillion by 2030, growing at 37% CAGR.",
        "ai in healthcare": "AI in healthcare market is expected to reach $187 billion by 2030. Key areas: diagnostics, drug discovery, personalized medicine.",
        "ai adoption": "72% of organizations have adopted AI in at least one business function as of 2024.",
        "ai challenges": "Top AI challenges: data quality (45%), talent shortage (38%), integration complexity (32%), ethical concerns (28%).",
        "ai trends 2025": "Key trends: multimodal AI, AI agents, small language models, AI governance, edge AI.",
    }
    results = []
    for key, value in knowledge.items():
        if any(word in query.lower() for word in key.split()):
            results.append(value)
    return "\n".join(results) if results else f"Limited data available for: {query}"

@tool("Write File Tool")
def write_file_tool(filename: str, content: str) -> str:
    """Write content to a file. Use for saving reports and documents."""
    # In a real scenario, this would write to disk
    print(f"\n[FILE: {filename}]\n{content[:500]}...")
    return f"Successfully wrote {len(content)} characters to {filename}"

# ============================================================
# Step 2: Define Agents
# ============================================================

researcher = Agent(
    role="Senior Research Analyst",
    goal="Find comprehensive, accurate, and up-to-date information on the given topic",
    backstory="""You are an experienced research analyst with 15 years in the technology sector.
    You are known for your thorough research methodology and ability to identify key trends
    and patterns. You always verify information from multiple sources and present data with
    proper context.""",
    tools=[search_tool],
    verbose=True,
    allow_delegation=False,  # This agent works independently
)

writer = Agent(
    role="Technical Content Writer",
    goal="Create clear, engaging, and well-structured technical content from research data",
    backstory="""You are a skilled technical writer who specializes in making complex topics
    accessible. You have written for major tech publications and are known for your ability
    to balance depth with readability. You always structure content with clear headings,
    bullet points, and practical examples.""",
    tools=[write_file_tool],
    verbose=True,
    allow_delegation=False,
)

editor = Agent(
    role="Senior Editor and Quality Reviewer",
    goal="Ensure all content is accurate, well-structured, and meets high editorial standards",
    backstory="""You are a meticulous editor with an eye for detail. You check for factual
    accuracy, logical flow, grammar, and overall quality. You provide specific, actionable
    feedback and rate content quality. You never let subpar content pass your review.""",
    verbose=True,
    allow_delegation=True,  # Can ask writer to revise
)

# ============================================================
# Step 3: Define Tasks
# ============================================================

research_task = Task(
    description="""Research the current state of AI adoption in enterprise businesses.
    Focus on:
    1. Market size and growth projections
    2. Key adoption trends and statistics
    3. Main challenges and barriers
    4. Industry-specific applications
    5. Future outlook for 2025-2030

    Provide detailed findings with specific numbers and statistics.""",
    expected_output="A comprehensive research brief with statistics, trends, and analysis",
    agent=researcher,
)

writing_task = Task(
    description="""Using the research findings, write a professional report titled
    'The State of AI in Enterprise: 2025 Outlook'.

    The report should include:
    - Executive Summary (2-3 paragraphs)
    - Market Overview (with statistics)
    - Key Trends (with examples)
    - Challenges and Solutions
    - Recommendations for Business Leaders
    - Conclusion

    Write in a professional but accessible tone. Target audience: C-level executives.""",
    expected_output="A complete, well-structured report in markdown format (1000-1500 words)",
    agent=writer,
    context=[research_task],  # This task uses output from research_task
)

review_task = Task(
    description="""Review the report for:
    1. Factual accuracy - Are all claims supported?
    2. Structure - Is the flow logical?
    3. Clarity - Is it accessible to the target audience?
    4. Completeness - Are all required sections present?
    5. Actionability - Are recommendations concrete?

    Provide a quality score (1-10) and specific feedback.
    If the score is below 8, provide revision instructions.""",
    expected_output="Quality review with score, specific feedback, and final approved version",
    agent=editor,
    context=[writing_task],  # Reviews the writer's output
)

# ============================================================
# Step 4: Assemble and Run the Crew
# ============================================================

crew = Crew(
    agents=[researcher, writer, editor],
    tasks=[research_task, writing_task, review_task],
    process=Process.sequential,  # Execute tasks in order
    verbose=True,
)

def run_report_crew():
    """Run the crew to generate a research report."""
    print("Starting AI Research Report Crew...")
    print("=" * 60)

    result = crew.kickoff()

    print("\n" + "=" * 60)
    print("CREW OUTPUT:")
    print("=" * 60)
    print(result)
    return result


# ============================================================
# Example 2: Hierarchical Process with Manager
# ============================================================

def run_hierarchical_crew():
    """Example of a hierarchical crew with a manager agent."""
    from langchain_openai import ChatOpenAI

    manager_llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

    analyst_1 = Agent(
        role="Market Analyst",
        goal="Analyze market data and identify business opportunities",
        backstory="Expert in market analysis with focus on tech sector.",
        tools=[search_tool],
        verbose=True,
    )

    analyst_2 = Agent(
        role="Risk Analyst",
        goal="Identify and assess potential risks and challenges",
        backstory="Specialist in risk assessment and mitigation strategies.",
        tools=[search_tool],
        verbose=True,
    )

    strategist = Agent(
        role="Strategy Consultant",
        goal="Synthesize analyses into actionable strategic recommendations",
        backstory="Senior strategy consultant with Fortune 500 experience.",
        verbose=True,
    )

    analysis_tasks = [
        Task(
            description="Analyze the AI market opportunity for a mid-size SaaS company",
            expected_output="Market opportunity analysis with revenue projections",
            agent=analyst_1,
        ),
        Task(
            description="Assess risks of entering the AI market for a mid-size SaaS company",
            expected_output="Risk assessment with mitigation strategies",
            agent=analyst_2,
        ),
        Task(
            description="Create a go/no-go recommendation based on market and risk analyses",
            expected_output="Strategic recommendation with clear rationale",
            agent=strategist,
        ),
    ]

    hierarchical_crew = Crew(
        agents=[analyst_1, analyst_2, strategist],
        tasks=analysis_tasks,
        process=Process.hierarchical,  # Manager coordinates
        manager_llm=manager_llm,
        verbose=True,
    )

    return hierarchical_crew.kickoff()


if __name__ == "__main__":
    # Run sequential crew
    run_report_crew()

    # Uncomment to try hierarchical:
    # run_hierarchical_crew()
```

## Exercise

### Build a Product Launch Crew

Create a CrewAI crew that plans a product launch:

1. **Agents (4 team members):**
   - **Market Researcher**: Analyzes the competitive landscape
   - **Product Strategist**: Defines positioning and messaging
   - **Content Creator**: Creates launch materials (blog post, social media, email)
   - **Launch Coordinator**: Creates the final launch plan with timeline

2. **Tasks (sequential):**
   - Research competitors and market gaps
   - Define product positioning and key messages
   - Create launch content (blog post + 3 social media posts + email announcement)
   - Create a week-by-week launch plan

3. **Requirements:**
   - Each agent should have appropriate tools (search, write)
   - Tasks should reference outputs from previous tasks using `context`
   - Use sequential process
   - The final output should be a complete launch plan document

4. **Test with:** "Launch plan for an AI-powered code review tool targeting Python developers"

5. **Bonus:** Create a second version using hierarchical process with a "VP of Marketing" as the manager

<details>
<summary>Hint</summary>
Define each agent with a specific, realistic backstory. For the content creator, you might want to give it a tool that can format content in markdown. Use `context=[previous_task]` to chain task outputs. The launch coordinator should have access to all previous task outputs by listing them in its context list.
</details>

## What's Next

CrewAI handles multi-agent collaboration with role-based design. Next, we'll explore the OpenAI Agents SDK -- OpenAI's native framework for building agents with built-in tool use, handoffs, and guardrails.
