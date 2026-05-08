# 04: Deployment Patterns

## Overview

Moving agents from prototypes to production requires addressing real-world concerns: handling concurrent users, managing long-running tasks, streaming responses, scaling infrastructure, and monitoring health. This topic covers the deployment patterns and architecture decisions you need to make when shipping agent systems that real users depend on.

## Key Concepts

- **Async Execution**: Running agent tasks without blocking the main thread
- **Streaming Responses**: Sending partial results to users in real-time
- **Task Queues**: Managing long-running agent jobs with background workers
- **Scaling Strategies**: Horizontal scaling, load balancing, and queue-based architectures
- **State Management**: Persisting agent state across requests and restarts
- **Health Monitoring**: Tracking agent health, performance, and errors in production

## Explanation

### Production Architecture

```
┌──────────────────────────────────────────────────────────┐
│                    PRODUCTION ARCHITECTURE                 │
│                                                            │
│  Users                                                     │
│    │                                                       │
│    ▼                                                       │
│  ┌────────────┐     ┌─────────────┐     ┌──────────┐    │
│  │ API Gateway │────▶│ Load        │────▶│ Agent    │    │
│  │ (auth,rate) │     │ Balancer    │     │ Server 1 │    │
│  └────────────┘     └─────────────┘     ├──────────┤    │
│                           │              │ Agent    │    │
│                           └─────────────▶│ Server 2 │    │
│                                          └──────┬───┘    │
│                                                  │        │
│  ┌────────────┐     ┌─────────────┐     ┌──────▼───┐    │
│  │ Redis      │     │ Task Queue  │     │ LLM API  │    │
│  │ (state,    │     │ (Celery/    │     │ (OpenAI/ │    │
│  │  cache)    │     │  Bull)      │     │  Claude) │    │
│  └────────────┘     └─────────────┘     └──────────┘    │
│                                                            │
│  ┌────────────┐     ┌─────────────┐     ┌──────────┐    │
│  │ PostgreSQL │     │ Vector DB   │     │ Monitoring│    │
│  │ (sessions) │     │ (RAG)       │     │ (metrics) │    │
│  └────────────┘     └─────────────┘     └──────────┘    │
└──────────────────────────────────────────────────────────┘
```

### Pattern 1: Synchronous API (Simple)

For quick agent tasks (< 30 seconds):

```python
@app.post("/chat")
async def chat(request: ChatRequest):
    result = await agent.run(request.message)
    return {"response": result}
```

### Pattern 2: Streaming (Real-time)

For medium tasks where users want to see progress:

```python
@app.post("/chat/stream")
async def chat_stream(request: ChatRequest):
    async def generate():
        async for chunk in agent.stream(request.message):
            yield f"data: {json.dumps(chunk)}\n\n"
    return StreamingResponse(generate(), media_type="text/event-stream")
```

### Pattern 3: Async with Polling (Long-running)

For tasks that take minutes:

```
1. POST /tasks → Returns task_id
2. GET /tasks/{id} → Returns status (pending/running/complete)
3. GET /tasks/{id}/result → Returns final result
```

### Pattern 4: WebSocket (Interactive)

For real-time bidirectional communication:

```python
@app.websocket("/agent")
async def agent_ws(websocket):
    await websocket.accept()
    while True:
        message = await websocket.receive_text()
        async for chunk in agent.stream(message):
            await websocket.send_json(chunk)
```

### Scaling Strategies

| Strategy | When | How |
|----------|------|-----|
| Vertical | Few users, simple agents | Bigger server |
| Horizontal | Many users | Multiple servers + load balancer |
| Queue-based | Long-running tasks | Task queue + workers |
| Serverless | Bursty traffic | AWS Lambda / Cloud Functions |

### State Management

Agents need persistent state for:
- **Conversation history**: Store in database per session
- **Checkpoints**: Save mid-execution state for resume
- **User preferences**: Store user-specific agent configuration
- **Tool results cache**: Avoid redundant tool calls

## Example

```python
# pip install fastapi uvicorn redis celery

from fastapi import FastAPI, WebSocket, BackgroundTasks
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
import openai
import json
import asyncio
import uuid
import time
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()

app = FastAPI(title="Agent API")
llm_client = openai.OpenAI()

# ============================================================
# In-Memory State (use Redis/PostgreSQL in production)
# ============================================================

sessions = {}   # session_id -> conversation history
tasks = {}      # task_id -> task state
metrics = {"total_requests": 0, "total_tokens": 0, "errors": 0}

# ============================================================
# Agent Core
# ============================================================

class AgentCore:
    """Core agent logic, separated from deployment concerns."""

    def __init__(self):
        self.tools = [
            {
                "type": "function",
                "function": {
                    "name": "search",
                    "description": "Search for information",
                    "parameters": {
                        "type": "object",
                        "properties": {"query": {"type": "string"}},
                        "required": ["query"]
                    }
                }
            }
        ]

    def _execute_tool(self, name: str, args: dict) -> str:
        if name == "search":
            return f"Search result for '{args.get('query', '')}': relevant information here."
        return "Unknown tool"

    def run_sync(self, messages: list) -> tuple[str, int]:
        """Synchronous agent execution. Returns (response, tokens_used)."""
        total_tokens = 0

        for _ in range(5):
            response = llm_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=messages,
                tools=self.tools,
                temperature=0,
            )
            total_tokens += response.usage.total_tokens
            msg = response.choices[0].message
            messages.append(msg)

            if not msg.tool_calls:
                return msg.content, total_tokens

            for tc in msg.tool_calls:
                result = self._execute_tool(tc.function.name, json.loads(tc.function.arguments))
                messages.append({"role": "tool", "tool_call_id": tc.id, "content": result})

        return "Max steps reached", total_tokens

    async def stream(self, messages: list):
        """Streaming agent execution. Yields chunks."""
        for _ in range(5):
            stream = llm_client.chat.completions.create(
                model="gpt-4o-mini",
                messages=messages,
                tools=self.tools,
                temperature=0,
                stream=True,
            )

            full_content = ""
            tool_calls = []

            for chunk in stream:
                delta = chunk.choices[0].delta

                if delta.content:
                    full_content += delta.content
                    yield {"type": "text", "content": delta.content}

                if delta.tool_calls:
                    for tc in delta.tool_calls:
                        if tc.index >= len(tool_calls):
                            tool_calls.append({"id": tc.id, "name": "", "arguments": ""})
                        if tc.function:
                            if tc.function.name:
                                tool_calls[tc.index]["name"] = tc.function.name
                            if tc.function.arguments:
                                tool_calls[tc.index]["arguments"] += tc.function.arguments

            if not tool_calls:
                yield {"type": "done", "content": full_content}
                return

            # Execute tools
            messages.append({"role": "assistant", "content": full_content, "tool_calls": [
                {"id": tc["id"], "type": "function", "function": {"name": tc["name"], "arguments": tc["arguments"]}}
                for tc in tool_calls
            ]})

            for tc in tool_calls:
                args = json.loads(tc["arguments"]) if tc["arguments"] else {}
                result = self._execute_tool(tc["name"], args)
                yield {"type": "tool", "name": tc["name"], "result": result}
                messages.append({"role": "tool", "tool_call_id": tc["id"], "content": result})


agent = AgentCore()

# ============================================================
# API Models
# ============================================================

class ChatRequest(BaseModel):
    message: str
    session_id: str = None

class TaskResponse(BaseModel):
    task_id: str
    status: str

# ============================================================
# Pattern 1: Synchronous Endpoint
# ============================================================

@app.post("/chat")
async def chat_sync(request: ChatRequest):
    """Simple synchronous chat endpoint."""
    metrics["total_requests"] += 1

    # Get or create session
    session_id = request.session_id or str(uuid.uuid4())
    if session_id not in sessions:
        sessions[session_id] = [
            {"role": "system", "content": "You are a helpful assistant. Use tools when needed."}
        ]

    messages = sessions[session_id]
    messages.append({"role": "user", "content": request.message})

    response, tokens = agent.run_sync(messages)
    metrics["total_tokens"] += tokens

    messages.append({"role": "assistant", "content": response})
    sessions[session_id] = messages

    return {
        "response": response,
        "session_id": session_id,
        "tokens_used": tokens,
    }

# ============================================================
# Pattern 2: Streaming Endpoint (SSE)
# ============================================================

@app.post("/chat/stream")
async def chat_stream(request: ChatRequest):
    """Server-Sent Events streaming endpoint."""
    session_id = request.session_id or str(uuid.uuid4())
    if session_id not in sessions:
        sessions[session_id] = [
            {"role": "system", "content": "You are a helpful assistant."}
        ]

    messages = sessions[session_id]
    messages.append({"role": "user", "content": request.message})

    async def event_generator():
        async for chunk in agent.stream(messages):
            yield f"data: {json.dumps(chunk)}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")

# ============================================================
# Pattern 3: Async Task Endpoint
# ============================================================

@app.post("/tasks", response_model=TaskResponse)
async def create_task(request: ChatRequest, background_tasks: BackgroundTasks):
    """Create a long-running agent task."""
    task_id = str(uuid.uuid4())
    tasks[task_id] = {
        "status": "pending",
        "created_at": datetime.now().isoformat(),
        "result": None,
        "error": None,
    }

    # Run in background
    background_tasks.add_task(execute_task, task_id, request.message)

    return TaskResponse(task_id=task_id, status="pending")

def execute_task(task_id: str, message: str):
    """Background task execution."""
    tasks[task_id]["status"] = "running"

    try:
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": message}
        ]
        result, tokens = agent.run_sync(messages)
        tasks[task_id]["status"] = "completed"
        tasks[task_id]["result"] = result
        tasks[task_id]["tokens_used"] = tokens
    except Exception as e:
        tasks[task_id]["status"] = "failed"
        tasks[task_id]["error"] = str(e)
        metrics["errors"] += 1

@app.get("/tasks/{task_id}")
async def get_task(task_id: str):
    """Check task status."""
    if task_id not in tasks:
        return {"error": "Task not found"}
    return tasks[task_id]

# ============================================================
# Pattern 4: WebSocket (Interactive)
# ============================================================

@app.websocket("/ws/chat")
async def websocket_chat(websocket: WebSocket):
    """WebSocket endpoint for real-time chat."""
    await websocket.accept()

    messages = [
        {"role": "system", "content": "You are a helpful assistant."}
    ]

    try:
        while True:
            data = await websocket.receive_text()
            user_msg = json.loads(data)

            messages.append({"role": "user", "content": user_msg["message"]})

            async for chunk in agent.stream(messages):
                await websocket.send_json(chunk)

    except Exception:
        await websocket.close()

# ============================================================
# Health & Metrics
# ============================================================

@app.get("/health")
async def health():
    return {
        "status": "healthy",
        "uptime": "running",
        "metrics": metrics,
        "active_sessions": len(sessions),
        "pending_tasks": sum(1 for t in tasks.values() if t["status"] == "pending"),
    }

# ============================================================
# Run: uvicorn deployment_patterns:app --reload
# ============================================================
```

## Exercise

### Build a Production-Ready Agent Service

Create a complete agent deployment with:

1. **API Layer:**
   - `/chat` (sync), `/chat/stream` (SSE), `/tasks` (async), `/ws` (WebSocket)
   - Authentication (API key in header)
   - Rate limiting (10 req/min per API key)
   - Request/response logging

2. **State Management:**
   - Session persistence using SQLite (or Redis mock)
   - Conversation history per session with max length (summarize when too long)
   - Task status tracking with TTL (auto-delete after 1 hour)

3. **Scaling:**
   - Use a task queue (even simulated) for long-running tasks
   - Implement retry logic for failed LLM API calls (exponential backoff)
   - Add request timeout (30s for sync, 5min for async)

4. **Monitoring:**
   - `/metrics` endpoint showing: request count, error rate, avg latency, token usage, cost
   - Structured JSON logging for all requests
   - Error alerting (print alert when error rate > 5%)

5. **Test with:**
   - Concurrent requests (use `asyncio.gather` or `httpx.AsyncClient`)
   - Long-running task that takes multiple agent steps
   - WebSocket interactive session
   - Error scenarios (simulate LLM API failure)

<details>
<summary>Hint</summary>
For SQLite sessions, use `aiosqlite` for async access. For rate limiting, track request timestamps per API key in a dictionary. For retry logic, use `tenacity` library: `@retry(wait=wait_exponential(min=1, max=60), stop=stop_after_attempt(3))`. For concurrent testing, use `httpx.AsyncClient` with `asyncio.gather()` to send 10 requests simultaneously.
</details>

## What's Next

The final topic in this course covers the Model Context Protocol (MCP) -- the emerging standard for connecting agents to external tools and data sources in a standardized way.
