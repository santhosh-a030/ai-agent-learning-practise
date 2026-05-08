# 05: MCP (Model Context Protocol)

## Overview

The Model Context Protocol (MCP) is an open standard developed by Anthropic for connecting AI agents to external tools, data sources, and services. Think of it like USB for AI agents -- a universal connector that lets any agent talk to any tool through a standardized interface. Instead of writing custom integrations for every tool, MCP provides a common protocol that both tool providers and agent frameworks can implement, enabling a plug-and-play ecosystem.

## Key Concepts

- **MCP Server**: A service that exposes tools, resources, and prompts via the MCP protocol
- **MCP Client**: An agent or application that connects to MCP servers to use their capabilities
- **Tools**: Functions that MCP servers expose for agents to call (search, query, create, etc.)
- **Resources**: Data sources that MCP servers expose for reading (files, database records, etc.)
- **Prompts**: Pre-defined prompt templates that MCP servers provide
- **Transport**: How client and server communicate (stdio, HTTP/SSE)

## Explanation

### Why MCP?

Before MCP, every agent-tool integration was custom:

```
WITHOUT MCP:
Agent A ──custom code──▶ Slack API
Agent A ──custom code──▶ GitHub API
Agent A ──custom code──▶ Database
Agent B ──different custom code──▶ Slack API  (duplicated!)
Agent B ──different custom code──▶ GitHub API  (duplicated!)

WITH MCP:
Agent A ──MCP──▶ MCP Server (Slack)
Agent A ──MCP──▶ MCP Server (GitHub)
Agent A ──MCP──▶ MCP Server (Database)
Agent B ──MCP──▶ MCP Server (Slack)    (same server!)
Agent B ──MCP──▶ MCP Server (GitHub)   (same server!)
```

### MCP Architecture

```
┌──────────────────────────────────────────────────────────┐
│                    MCP ARCHITECTURE                       │
│                                                            │
│  ┌────────────┐    MCP Protocol    ┌──────────────┐      │
│  │            │◀──────────────────▶│ MCP Server:  │      │
│  │   Agent    │    (tools,         │ GitHub       │      │
│  │   (MCP     │     resources,     └──────────────┘      │
│  │   Client)  │     prompts)                              │
│  │            │                    ┌──────────────┐      │
│  │            │◀──────────────────▶│ MCP Server:  │      │
│  │            │                    │ Database     │      │
│  │            │                    └──────────────┘      │
│  │            │                                           │
│  │            │◀──────────────────▶┌──────────────┐      │
│  └────────────┘                    │ MCP Server:  │      │
│                                    │ File System  │      │
│                                    └──────────────┘      │
└──────────────────────────────────────────────────────────┘
```

### MCP Server Components

An MCP server can expose three types of capabilities:

**1. Tools**: Actions the agent can perform
```python
@server.tool()
async def create_issue(title: str, body: str, labels: list[str]) -> str:
    """Create a new GitHub issue."""
    # Implementation
    return f"Issue #{issue_number} created"
```

**2. Resources**: Data the agent can read
```python
@server.resource("github://repos/{owner}/{repo}/issues")
async def list_issues(owner: str, repo: str) -> list:
    """List issues in a repository."""
    return issues
```

**3. Prompts**: Reusable prompt templates
```python
@server.prompt()
async def code_review_prompt(code: str, language: str) -> str:
    """Generate a code review prompt."""
    return f"Review this {language} code for bugs and style:\n{code}"
```

### Transport Mechanisms

| Transport | How | Best For |
|-----------|-----|----------|
| **stdio** | stdin/stdout | Local tools, CLI integration |
| **HTTP+SSE** | HTTP requests + Server-Sent Events | Remote servers, web services |

### MCP Ecosystem

Growing ecosystem of pre-built MCP servers:
- **File System**: Read/write/search files
- **GitHub**: Issues, PRs, repos, actions
- **Slack**: Send/read messages, manage channels
- **PostgreSQL/SQLite**: Query databases
- **Google Drive**: Read/search documents
- **Brave Search**: Web search
- **And many more...**

### MCP vs Direct API Integration

| Aspect | Direct API | MCP |
|--------|-----------|-----|
| Setup | Custom per API | Standard protocol |
| Maintenance | Update each integration | Update server once |
| Discovery | Manual documentation | Auto-discovery |
| Reusability | Limited | Any MCP client can use |
| Type safety | Manual | Schema-based |
| Auth handling | Per integration | Standardized |

## Example

```python
# pip install mcp

# ============================================================
# Example 1: Building an MCP Server
# ============================================================

# file: my_mcp_server.py

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import Tool, TextContent, Resource
import json
import sqlite3

# Create an MCP server
server = Server("my-knowledge-base")

# --- Simulated knowledge base ---
KB = {
    "refund_policy": "30-day money-back guarantee. Refunds processed in 5-7 business days.",
    "pricing": "Basic: $29/mo, Pro: $99/mo, Enterprise: custom.",
    "api_limits": "Basic: 500 req/min, Pro: 2000 req/min, Enterprise: unlimited.",
    "setup_guide": "1. Create account 2. Generate API key 3. Install SDK 4. Initialize client.",
}

# --- Define Tools ---

@server.list_tools()
async def list_tools():
    """List available tools."""
    return [
        Tool(
            name="search_kb",
            description="Search the knowledge base for information about our products and policies.",
            inputSchema={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query"
                    }
                },
                "required": ["query"]
            }
        ),
        Tool(
            name="create_ticket",
            description="Create a support ticket for issues that need human attention.",
            inputSchema={
                "type": "object",
                "properties": {
                    "subject": {"type": "string", "description": "Ticket subject"},
                    "priority": {
                        "type": "string",
                        "enum": ["low", "medium", "high", "urgent"],
                        "description": "Ticket priority"
                    },
                    "description": {"type": "string", "description": "Detailed description"}
                },
                "required": ["subject", "priority", "description"]
            }
        ),
    ]

@server.call_tool()
async def call_tool(name: str, arguments: dict):
    """Execute a tool."""
    if name == "search_kb":
        query = arguments["query"].lower()
        results = []
        for key, value in KB.items():
            if any(word in key for word in query.split()):
                results.append(f"[{key}]: {value}")
        content = "\n".join(results) if results else "No matching articles found."
        return [TextContent(type="text", text=content)]

    elif name == "create_ticket":
        ticket_id = f"TKT-{hash(arguments['subject']) % 10000:04d}"
        return [TextContent(
            type="text",
            text=f"Ticket {ticket_id} created: {arguments['subject']} (Priority: {arguments['priority']})"
        )]

    raise ValueError(f"Unknown tool: {name}")

# --- Define Resources ---

@server.list_resources()
async def list_resources():
    """List available resources."""
    return [
        Resource(
            uri="kb://articles",
            name="Knowledge Base Articles",
            description="All articles in the knowledge base",
            mimeType="application/json"
        ),
    ]

@server.read_resource()
async def read_resource(uri: str):
    """Read a resource."""
    if uri == "kb://articles":
        return json.dumps(KB, indent=2)
    raise ValueError(f"Unknown resource: {uri}")

# --- Run the server ---

async def main():
    async with stdio_server() as (read_stream, write_stream):
        await server.run(read_stream, write_stream)

if __name__ == "__main__":
    import asyncio
    asyncio.run(main())


# ============================================================
# Example 2: MCP Client (Connecting to MCP Servers)
# ============================================================

# file: my_mcp_client.py

from mcp.client import ClientSession
from mcp.client.stdio import stdio_client, StdioServerParameters
import asyncio

async def run_mcp_client():
    """Connect to an MCP server and use its tools."""

    # Connect to the MCP server
    server_params = StdioServerParameters(
        command="python",
        args=["my_mcp_server.py"],
    )

    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            # Initialize the connection
            await session.initialize()

            # Discover available tools
            tools = await session.list_tools()
            print("Available tools:")
            for tool in tools.tools:
                print(f"  - {tool.name}: {tool.description}")

            # Discover available resources
            resources = await session.list_resources()
            print("\nAvailable resources:")
            for resource in resources.resources:
                print(f"  - {resource.uri}: {resource.name}")

            # Use a tool
            print("\n--- Searching Knowledge Base ---")
            result = await session.call_tool("search_kb", {"query": "pricing plans"})
            for content in result.content:
                print(f"Result: {content.text}")

            # Create a ticket
            print("\n--- Creating Ticket ---")
            result = await session.call_tool("create_ticket", {
                "subject": "API returning 500 errors",
                "priority": "high",
                "description": "Multiple users reporting server errors on /api/v2/users endpoint"
            })
            for content in result.content:
                print(f"Result: {content.text}")

            # Read a resource
            print("\n--- Reading Resource ---")
            resource_content = await session.read_resource("kb://articles")
            print(f"KB Articles: {resource_content.contents[0].text[:200]}...")


# ============================================================
# Example 3: Agent Using MCP Tools
# ============================================================

import openai
from dotenv import load_dotenv

load_dotenv()

openai_client = openai.OpenAI()

async def agent_with_mcp(question: str):
    """Agent that uses MCP tools to answer questions."""

    server_params = StdioServerParameters(
        command="python",
        args=["my_mcp_server.py"],
    )

    async with stdio_client(server_params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            # Get available tools and convert to OpenAI format
            mcp_tools = await session.list_tools()
            openai_tools = []
            for tool in mcp_tools.tools:
                openai_tools.append({
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": tool.inputSchema,
                    }
                })

            # Run agent loop
            messages = [
                {"role": "system", "content": "You are a customer support agent. Use the available tools to help customers."},
                {"role": "user", "content": question}
            ]

            print(f"\nQuestion: {question}")
            print("-" * 50)

            for _ in range(5):
                response = openai_client.chat.completions.create(
                    model="gpt-4o-mini",
                    messages=messages,
                    tools=openai_tools,
                    temperature=0,
                )

                msg = response.choices[0].message
                messages.append(msg)

                if not msg.tool_calls:
                    print(f"\nAnswer: {msg.content}")
                    return msg.content

                for tc in msg.tool_calls:
                    args = json.loads(tc.function.arguments)
                    print(f"  [MCP Tool] {tc.function.name}({args})")

                    # Call tool through MCP
                    result = await session.call_tool(tc.function.name, args)
                    result_text = " ".join(c.text for c in result.content)

                    print(f"  [Result] {result_text[:100]}")

                    messages.append({
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "content": result_text,
                    })


# Run examples
if __name__ == "__main__":
    # Example 2: MCP Client
    print("=" * 60)
    print("MCP CLIENT")
    print("=" * 60)
    asyncio.run(run_mcp_client())

    # Example 3: Agent with MCP
    print("\n" + "=" * 60)
    print("AGENT WITH MCP")
    print("=" * 60)
    asyncio.run(agent_with_mcp("What are your pricing plans? Also, the API is giving me errors."))
```

## Exercise

### Build a Multi-Service MCP Agent

Create an agent that connects to multiple MCP servers:

1. **MCP Server 1: File Manager**
   - Tools: `list_files(directory)`, `read_file(path)`, `write_file(path, content)`
   - Resources: `file://{path}` for direct file access
   - Sandboxed to a specific directory

2. **MCP Server 2: Todo Manager**
   - Tools: `add_todo(title, priority)`, `list_todos()`, `complete_todo(id)`, `delete_todo(id)`
   - Resources: `todos://all`, `todos://pending`, `todos://completed`
   - Persists to a JSON file

3. **MCP Server 3: Web Search**
   - Tools: `search(query, max_results)`, `fetch_url(url)`
   - Resources: `search://history` (recent searches)

4. **Agent that uses all three:**
   - Connects to all three MCP servers
   - Discovers tools from each server
   - Can use any tool from any server
   - Example task: "Search for Python best practices, save the key points to a file, and add a todo to review them later"

5. **Requirements:**
   - Each MCP server runs as a separate process
   - Agent auto-discovers available tools on startup
   - Handle server disconnection gracefully
   - Log all MCP interactions

6. **Bonus:** Create an MCP server registry that lists available servers and their capabilities

<details>
<summary>Hint</summary>
Create each MCP server as a separate Python file. In the agent, create multiple `ClientSession` instances (one per server). Merge the tool lists from all servers, prefixing tool names with the server name to avoid conflicts (e.g., `files.read_file`, `todos.add_todo`). For the registry, create a JSON file listing each server's command, args, and description. For error handling, wrap each MCP call in try/except and continue with other servers if one fails.
</details>

## Course Complete!

Congratulations! You've completed the full AI Agentic Development course, covering:

- **Foundations**: What agents are, LLM basics, tool use, and memory
- **Core Patterns**: ReAct, planning, reflection, and multi-step tool chains
- **Frameworks**: LangGraph, CrewAI, OpenAI Agents SDK, and Anthropic Claude SDK
- **Multi-Agent Systems**: Architectures, communication, and human-in-the-loop
- **Production**: RAG, evaluation, guardrails, deployment, and MCP

### Where to Go From Here

1. **Build a real project**: Pick a problem and build an end-to-end agent solution
2. **Contribute to open source**: LangGraph, CrewAI, and MCP servers all welcome contributions
3. **Stay current**: Follow Anthropic, OpenAI, LangChain, and CrewAI for updates
4. **Experiment**: Try different patterns and frameworks for the same problem to understand trade-offs
5. **Share knowledge**: Write about what you've learned, teach others

The AI agent space is evolving rapidly. The patterns and principles you've learned here will serve as a solid foundation, even as specific tools and frameworks change.
