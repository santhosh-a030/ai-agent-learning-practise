# 03: Tool Use & Function Calling

## Overview

Tool use (also called function calling) is what transforms an LLM from a text generator into an agent. It allows the model to request the execution of specific functions -- like searching the web, querying a database, or calling an API -- and then use the results to continue reasoning. Without tools, agents are limited to what they already know. With tools, they can interact with the real world.

## Key Concepts

- **Function Calling Protocol**: How LLMs request tool execution via structured JSON
- **Tool Definitions**: Describing tools with name, description, and parameter schemas
- **Tool Execution Loop**: LLM requests tool -> your code executes it -> result fed back
- **Parallel Tool Calls**: When the LLM calls multiple tools simultaneously
- **Tool Choice Control**: Forcing or preventing tool use (`auto`, `required`, `none`)
- **Error Handling**: What to do when tools fail

## Explanation

### How Function Calling Works

The function calling flow has three participants: your code, the LLM, and the tools.

```
Your Code                    LLM                      Tools
   │                          │                         │
   │── Send messages + ──────>│                         │
   │   tool definitions       │                         │
   │                          │── "I need to call ─────>│
   │                          │   get_weather(London)"  │
   │<── Tool call request ────│                         │
   │                          │                         │
   │── Execute tool ──────────────────────────────────>│
   │<── Tool result ──────────────────────────────────-│
   │                          │                         │
   │── Send tool result ─────>│                         │
   │                          │── Reasoning with ──────>│
   │                          │   tool results          │
   │<── Final answer ─────────│                         │
```

The LLM never actually executes tools. It outputs a structured request saying "please call function X with arguments Y." Your code is responsible for executing the tool and feeding the result back.

### Tool Definitions

Tools are defined using JSON Schema. The better your tool descriptions, the better the LLM will use them.

```python
# OpenAI format
tools = [
    {
        "type": "function",
        "function": {
            "name": "search_database",
            "description": "Search the product database. Use this when the user asks about product availability, pricing, or specifications. Returns matching products as JSON.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query (product name, category, or keyword)"
                    },
                    "max_results": {
                        "type": "integer",
                        "description": "Maximum number of results to return (default: 5)",
                        "default": 5
                    },
                    "category": {
                        "type": "string",
                        "enum": ["electronics", "clothing", "food", "books"],
                        "description": "Optional category filter"
                    }
                },
                "required": ["query"]
            }
        }
    }
]
```

**Tips for good tool definitions:**
- **Name**: Use clear, verb-noun format (`search_database`, `send_email`, `create_ticket`)
- **Description**: Explain WHEN to use the tool, not just what it does
- **Parameters**: Use descriptive names, add descriptions, specify enums for constrained values
- **Required**: Only mark parameters as required if the tool can't work without them

### Anthropic (Claude) Tool Format

Claude uses a slightly different format:

```python
tools = [
    {
        "name": "search_database",
        "description": "Search the product database for items matching a query.",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Search query"
                },
                "max_results": {
                    "type": "integer",
                    "description": "Max results to return"
                }
            },
            "required": ["query"]
        }
    }
]
```

### Parallel Tool Calls

Modern LLMs can request multiple tool calls in a single response. This is efficient for independent operations:

```python
# The LLM might return multiple tool calls at once:
# tool_calls = [
#     {"function": {"name": "get_weather", "arguments": '{"city": "London"}'}},
#     {"function": {"name": "get_weather", "arguments": '{"city": "Paris"}'}},
# ]

# You should execute them in parallel:
import asyncio

async def execute_tools_parallel(tool_calls):
    tasks = []
    for tc in tool_calls:
        func = tool_map[tc.function.name]
        args = json.loads(tc.function.arguments)
        tasks.append(asyncio.to_thread(func, **args))
    return await asyncio.gather(*tasks)
```

### Tool Choice Control

You can control whether and how the LLM uses tools:

```python
# Let the LLM decide (default)
tool_choice="auto"

# Force the LLM to use a tool (any tool)
tool_choice="required"

# Force a specific tool
tool_choice={"type": "function", "function": {"name": "search_database"}}

# Prevent tool use entirely
tool_choice="none"
```

### Handling Tool Errors

Tools can fail. Your agent needs to handle this gracefully:

```python
def execute_tool(tool_call):
    try:
        func = tool_map[tool_call.function.name]
        args = json.loads(tool_call.function.arguments)
        result = func(**args)
        return {"success": True, "result": result}
    except KeyError:
        return {"success": False, "error": f"Unknown tool: {tool_call.function.name}"}
    except json.JSONDecodeError:
        return {"success": False, "error": "Invalid arguments format"}
    except Exception as e:
        return {"success": False, "error": f"Tool execution failed: {str(e)}"}
```

When you feed an error back to the LLM, it can often self-correct -- retrying with different arguments or choosing a different tool.

## Example

```python
import openai
import json
import sqlite3
from dotenv import load_dotenv

load_dotenv()

client = openai.OpenAI()

# --- Create a sample database ---
def setup_database():
    conn = sqlite3.connect(":memory:")
    cursor = conn.cursor()
    cursor.execute("""
        CREATE TABLE products (
            id INTEGER PRIMARY KEY,
            name TEXT,
            category TEXT,
            price REAL,
            in_stock INTEGER
        )
    """)
    products = [
        (1, "Wireless Mouse", "electronics", 29.99, 150),
        (2, "Mechanical Keyboard", "electronics", 89.99, 45),
        (3, "Python Crash Course", "books", 35.99, 200),
        (4, "USB-C Hub", "electronics", 49.99, 0),
        (5, "Clean Code", "books", 42.99, 78),
        (6, "Noise Cancelling Headphones", "electronics", 199.99, 23),
    ]
    cursor.executemany("INSERT INTO products VALUES (?, ?, ?, ?, ?)", products)
    conn.commit()
    return conn

db = setup_database()

# --- Define tools ---
def search_products(query: str, category: str = None) -> str:
    """Search products in the database."""
    cursor = db.cursor()
    sql = "SELECT name, category, price, in_stock FROM products WHERE name LIKE ?"
    params = [f"%{query}%"]

    if category:
        sql += " AND category = ?"
        params.append(category)

    cursor.execute(sql, params)
    results = cursor.fetchall()

    if not results:
        return json.dumps({"products": [], "message": "No products found"})

    products = [
        {"name": r[0], "category": r[1], "price": r[2], "in_stock": r[3]}
        for r in results
    ]
    return json.dumps({"products": products})

def check_inventory(product_name: str) -> str:
    """Check if a specific product is in stock."""
    cursor = db.cursor()
    cursor.execute(
        "SELECT name, in_stock FROM products WHERE name LIKE ?",
        [f"%{product_name}%"]
    )
    result = cursor.fetchone()
    if not result:
        return json.dumps({"error": "Product not found"})
    return json.dumps({"product": result[0], "in_stock": result[1], "available": result[1] > 0})

def calculate_total(items: list) -> str:
    """Calculate total price for a list of items with quantities."""
    cursor = db.cursor()
    total = 0
    breakdown = []

    for item in items:
        cursor.execute("SELECT name, price FROM products WHERE name LIKE ?", [f"%{item['name']}%"])
        result = cursor.fetchone()
        if result:
            subtotal = result[1] * item.get("quantity", 1)
            total += subtotal
            breakdown.append({"product": result[0], "price": result[1], "quantity": item.get("quantity", 1), "subtotal": subtotal})

    return json.dumps({"breakdown": breakdown, "total": round(total, 2)})

# Tool definitions for the LLM
tools = [
    {
        "type": "function",
        "function": {
            "name": "search_products",
            "description": "Search for products in the store database. Use when the user asks about available products or wants to find something.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search term"},
                    "category": {
                        "type": "string",
                        "enum": ["electronics", "books", "clothing"],
                        "description": "Optional category filter"
                    }
                },
                "required": ["query"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "check_inventory",
            "description": "Check if a specific product is currently in stock. Use when the user asks about availability.",
            "parameters": {
                "type": "object",
                "properties": {
                    "product_name": {"type": "string", "description": "Name of the product to check"}
                },
                "required": ["product_name"]
            }
        }
    },
    {
        "type": "function",
        "function": {
            "name": "calculate_total",
            "description": "Calculate the total price for multiple items. Use when the user wants to know the cost of buying several products.",
            "parameters": {
                "type": "object",
                "properties": {
                    "items": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "name": {"type": "string"},
                                "quantity": {"type": "integer", "default": 1}
                            },
                            "required": ["name"]
                        },
                        "description": "List of items with optional quantities"
                    }
                },
                "required": ["items"]
            }
        }
    }
]

tool_map = {
    "search_products": search_products,
    "check_inventory": check_inventory,
    "calculate_total": lambda items: calculate_total(items),
}

def run_shopping_agent(user_message: str):
    """Run the shopping assistant agent."""
    messages = [
        {"role": "system", "content": "You are a helpful shopping assistant. Use the available tools to help customers find products, check availability, and calculate prices. Be friendly and helpful."},
        {"role": "user", "content": user_message}
    ]

    for step in range(5):
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages,
            tools=tools,
            temperature=0,
        )

        message = response.choices[0].message
        messages.append(message)

        if not message.tool_calls:
            print(f"\nAssistant: {message.content}")
            return

        # Execute all tool calls
        for tool_call in message.tool_calls:
            func_name = tool_call.function.name
            func_args = json.loads(tool_call.function.arguments)

            print(f"  [Tool] {func_name}({json.dumps(func_args)})")

            # Handle the calculate_total case specially (takes a list)
            if func_name == "calculate_total":
                result = calculate_total(func_args["items"])
            else:
                result = tool_map[func_name](**func_args)

            print(f"  [Result] {result}")

            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": result
            })

if __name__ == "__main__":
    print("=== Query 1: Search ===")
    run_shopping_agent("What electronics do you have under $50?")

    print("\n=== Query 2: Complex ===")
    run_shopping_agent("I want to buy a keyboard and a Python book. Are they in stock? What's the total?")
```

## Exercise

### Build a File System Agent

Create an agent with these three tools:

1. **`list_files(directory: str)`** -- Lists files in a directory
2. **`read_file(filepath: str)`** -- Reads and returns file contents
3. **`file_info(filepath: str)`** -- Returns file size, modified date, and type

**Requirements:**
- Define all three tools with proper JSON schemas
- Implement the agent loop that handles tool calls
- Handle errors gracefully (e.g., file not found) and feed errors back to the LLM
- Test with: "Find all Python files in the current directory, read the largest one, and summarize what it does"
- Support parallel tool calls (if the LLM requests multiple tools at once)

**Constraints:**
- Only allow read operations (no writing or deleting)
- Limit file reading to files under 10KB
- Add these constraints to the system prompt and to the tool implementations

<details>
<summary>Hint</summary>
Use `os.listdir()`, `open().read()`, and `os.stat()` for the tool implementations. When defining tools, make the descriptions very clear about what each tool does and when to use it. The LLM will likely call `list_files` first, then `file_info` on multiple files to find the largest, then `read_file` on that file.
</details>

## What's Next

With tool use mastered, the next topic covers memory patterns -- how agents maintain context across conversations and persist information for long-running tasks.
