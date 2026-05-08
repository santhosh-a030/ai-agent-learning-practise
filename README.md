# AI Agentic Development - Complete Learning Path

## What is AI Agentic Development?

AI Agentic Development is the practice of building autonomous or semi-autonomous systems powered by Large Language Models (LLMs) that can reason, plan, use tools, and take actions to accomplish complex tasks. Unlike simple chatbots that respond to single prompts, AI agents operate in loops -- observing, thinking, acting, and learning from results -- to solve multi-step problems with minimal human intervention.

This is one of the most rapidly evolving fields in AI, with applications ranging from coding assistants and research agents to customer service automation and autonomous workflows.

## Why Learn This?

- Agents represent the next frontier beyond basic LLM prompting
- High demand for engineers who can build production-grade agent systems
- Applicable across industries: software engineering, finance, healthcare, operations
- Understanding agents deeply gives you an edge in evaluating and adopting AI tools

## How to Use These Materials

1. **Follow the phases in order** -- each phase builds on the previous one
2. **Read each topic file** -- they contain explanations, code examples, and exercises
3. **Do the exercises** -- hands-on practice is essential for mastery
4. **Use tracker.md** -- mark topics as complete to track your progress
5. **Use /practice** -- generate additional practice problems for any topic
6. **Use /explain** -- get deeper explanations of any topic file

## Recommended Learning Order

| Phase | Focus | Topics |
|-------|-------|--------|
| Phase 1 | Foundations | What agents are, LLM basics, tool use, memory |
| Phase 2 | Core Patterns | ReAct, planning, reflection, tool chains |
| Phase 3 | Frameworks | LangGraph, CrewAI, OpenAI SDK, Claude SDK |
| Phase 4 | Multi-Agent | Architectures, communication, human-in-the-loop |
| Phase 5 | Production | RAG, evaluation, safety, deployment, MCP |

## Prerequisites

- Python programming (intermediate level)
- Basic understanding of APIs and JSON
- An OpenAI or Anthropic API key (for running examples)
- Familiarity with `pip` and virtual environments

## Setup

```bash
# Create a virtual environment
python -m venv agent-env
source agent-env/bin/activate  # or agent-env\Scripts\activate on Windows

# Install core dependencies (you'll add more as you progress)
pip install openai anthropic langchain langgraph crewai python-dotenv
```

Create a `.env` file in your working directory:
```
OPENAI_API_KEY=your-key-here
ANTHROPIC_API_KEY=your-key-here
```

## Start Here

Begin with: `phase-1-foundations/01-what-are-ai-agents.md`
