# 01: RAG for Agents

## Overview

Retrieval-Augmented Generation (RAG) gives agents access to external knowledge bases, enabling them to answer questions using up-to-date, domain-specific information rather than relying solely on the LLM's training data. For agents, RAG is typically implemented as a tool -- the agent decides when to search, what to search for, and how to use the results. This topic covers RAG architecture, embedding strategies, vector databases, and how to integrate RAG into agent workflows effectively.

## Key Concepts

- **Embeddings**: Converting text into numerical vectors that capture semantic meaning
- **Vector Databases**: Specialized databases for storing and searching embeddings
- **Chunking**: Breaking documents into smaller pieces for embedding and retrieval
- **Retrieval Pipeline**: Query → Embed → Search → Rank → Return relevant chunks
- **RAG as a Tool**: Agent decides when and how to use retrieval
- **Hybrid Search**: Combining semantic (vector) search with keyword search

## Explanation

### RAG Architecture for Agents

```
┌──────────────────────────────────────────────────────┐
│                 RAG-Enabled Agent                      │
│                                                        │
│  User Query: "What's our refund policy?"               │
│       ↓                                                │
│  Agent thinks: "I need to look up the refund policy"   │
│       ↓                                                │
│  Tool Call: search_knowledge("refund policy")          │
│       ↓                                                │
│  ┌──────────────────────────────────────────┐         │
│  │  RAG Pipeline                             │         │
│  │  1. Embed query → [0.12, -0.34, ...]     │         │
│  │  2. Search vector DB → Top 5 matches     │         │
│  │  3. Re-rank for relevance                │         │
│  │  4. Return best chunks                   │         │
│  └──────────────────────────────────────────┘         │
│       ↓                                                │
│  Agent receives context → Generates answer             │
└──────────────────────────────────────────────────────┘
```

### The Indexing Pipeline (Offline)

Before agents can search, you need to index your documents:

```
Documents → Chunk → Embed → Store in Vector DB

1. LOAD:   Read documents (PDF, HTML, markdown, etc.)
2. CHUNK:  Split into smaller pieces (500-1000 tokens each)
3. EMBED:  Convert each chunk to a vector using an embedding model
4. STORE:  Save vectors + metadata in a vector database
```

### Chunking Strategies

| Strategy | How | Best For |
|----------|-----|----------|
| Fixed size | Split every N tokens | Simple, works for most cases |
| Sentence | Split on sentence boundaries | Natural text |
| Paragraph | Split on paragraph breaks | Structured documents |
| Recursive | Try large chunks, split smaller if needed | Varied content |
| Semantic | Split when topic changes | Long documents |

### Vector Databases

| Database | Type | Key Feature |
|----------|------|-------------|
| ChromaDB | Embedded | Easy to start, good for prototypes |
| Pinecone | Cloud | Fully managed, scalable |
| Weaviate | Self-hosted/Cloud | Hybrid search built-in |
| Qdrant | Self-hosted/Cloud | High performance, filtering |
| pgvector | PostgreSQL extension | Use existing Postgres |
| FAISS | Library | Facebook's similarity search, very fast |

### RAG Quality Factors

1. **Chunk size**: Too small loses context, too large adds noise
2. **Overlap**: Chunks should overlap slightly (10-20%) to avoid losing boundary context
3. **Embedding model**: Better models = better retrieval
4. **Top-K**: How many results to return (usually 3-5)
5. **Re-ranking**: Score results by actual relevance, not just vector similarity

## Example

```python
# pip install chromadb openai langchain-text-splitters

import openai
import chromadb
import json
from dotenv import load_dotenv

load_dotenv()

client = openai.OpenAI()

# ============================================================
# Step 1: Create and Populate a Knowledge Base
# ============================================================

def setup_knowledge_base():
    """Create a vector database with sample documents."""

    # Sample documents (in production, these come from files, APIs, etc.)
    documents = [
        {
            "title": "Refund Policy",
            "content": """Our refund policy allows returns within 30 days of purchase.
            To request a refund: 1) Log into your account 2) Go to Order History
            3) Select the order 4) Click 'Request Refund'. Refunds are processed
            within 5-7 business days. Digital products can only be refunded if unused.
            Subscription refunds are prorated based on remaining time.""",
            "category": "policy"
        },
        {
            "title": "API Rate Limits",
            "content": """API rate limits by plan: Free tier: 100 requests/minute,
            Basic: 500 requests/minute, Pro: 2000 requests/minute,
            Enterprise: Custom limits. Rate limit headers: X-RateLimit-Limit,
            X-RateLimit-Remaining, X-RateLimit-Reset. When rate limited, the API
            returns 429 Too Many Requests. Implement exponential backoff for retries.""",
            "category": "technical"
        },
        {
            "title": "Authentication Guide",
            "content": """Authentication uses API keys and OAuth 2.0. To get an API key:
            1) Go to Settings > API Keys 2) Click 'Generate New Key' 3) Copy and store
            securely. API keys should be passed in the Authorization header:
            'Authorization: Bearer YOUR_API_KEY'. OAuth 2.0 is available for user-facing
            apps. Supported grant types: authorization_code, client_credentials.
            Token endpoint: https://api.example.com/oauth/token""",
            "category": "technical"
        },
        {
            "title": "Pricing Plans",
            "content": """Free: $0/month - 1000 API calls, community support.
            Basic: $29/month - 50,000 API calls, email support, basic analytics.
            Pro: $99/month - 500,000 API calls, priority support, advanced analytics,
            team collaboration. Enterprise: Custom pricing - unlimited API calls,
            dedicated support, SLA, custom integrations, SSO. All plans include
            14-day free trial. Annual billing saves 20%.""",
            "category": "billing"
        },
        {
            "title": "Troubleshooting Common Errors",
            "content": """Common API errors:
            - 400 Bad Request: Check your request body format. Ensure JSON is valid.
            - 401 Unauthorized: API key is missing or invalid. Regenerate if needed.
            - 403 Forbidden: Your plan doesn't include this endpoint. Upgrade required.
            - 404 Not Found: Check the endpoint URL. Ensure the resource exists.
            - 429 Rate Limited: You've exceeded your rate limit. Wait and retry.
            - 500 Internal Error: Our issue. Contact support with the request ID.""",
            "category": "technical"
        },
    ]

    # Initialize ChromaDB
    chroma_client = chromadb.Client()  # In-memory for demo; use PersistentClient for production

    collection = chroma_client.create_collection(
        name="knowledge_base",
        metadata={"hnsw:space": "cosine"}  # Use cosine similarity
    )

    # Chunk and embed documents
    for i, doc in enumerate(documents):
        # Simple chunking: split into paragraphs, then by sentences if too long
        chunks = chunk_text(doc["content"], max_tokens=200)

        for j, chunk in enumerate(chunks):
            collection.add(
                documents=[chunk],
                metadatas=[{"title": doc["title"], "category": doc["category"], "chunk_index": j}],
                ids=[f"doc_{i}_chunk_{j}"]
            )

    print(f"Indexed {collection.count()} chunks from {len(documents)} documents")
    return collection


def chunk_text(text: str, max_tokens: int = 200) -> list:
    """Simple chunking by sentences with overlap."""
    sentences = text.replace("\n", " ").split(". ")
    chunks = []
    current_chunk = []
    current_length = 0

    for sentence in sentences:
        sentence_tokens = len(sentence) // 4  # Rough token estimate
        if current_length + sentence_tokens > max_tokens and current_chunk:
            chunks.append(". ".join(current_chunk) + ".")
            # Keep last sentence for overlap
            current_chunk = [current_chunk[-1]] if current_chunk else []
            current_length = len(current_chunk[0]) // 4 if current_chunk else 0

        current_chunk.append(sentence.strip())
        current_length += sentence_tokens

    if current_chunk:
        chunks.append(". ".join(current_chunk))

    return chunks if chunks else [text]


# ============================================================
# Step 2: RAG Search Function (Agent Tool)
# ============================================================

def search_knowledge(query: str, collection, top_k: int = 3) -> str:
    """Search the knowledge base - used as an agent tool."""
    results = collection.query(
        query_texts=[query],
        n_results=top_k,
    )

    if not results["documents"][0]:
        return "No relevant information found in the knowledge base."

    # Format results
    formatted = []
    for doc, metadata in zip(results["documents"][0], results["metadatas"][0]):
        formatted.append(f"[{metadata['title']}] {doc}")

    return "\n\n".join(formatted)


# ============================================================
# Step 3: RAG-Enabled Agent
# ============================================================

def run_rag_agent(question: str, collection, max_steps: int = 5):
    """Agent that uses RAG to answer questions."""

    tools = [
        {
            "type": "function",
            "function": {
                "name": "search_knowledge",
                "description": "Search the company knowledge base for policies, technical docs, pricing info, and troubleshooting guides. Use this whenever the user asks about our products, services, or policies.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": {
                            "type": "string",
                            "description": "Search query - be specific about what you're looking for"
                        }
                    },
                    "required": ["query"]
                }
            }
        }
    ]

    messages = [
        {"role": "system", "content": """You are a helpful customer support agent.
Use the search_knowledge tool to find accurate information before answering.
Always cite which document your answer comes from.
If the knowledge base doesn't have the answer, say so honestly.
Never make up information."""},
        {"role": "user", "content": question}
    ]

    print(f"\nQuestion: {question}")
    print("-" * 50)

    for step in range(max_steps):
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages,
            tools=tools,
            temperature=0,
        )

        message = response.choices[0].message
        messages.append(message)

        if not message.tool_calls:
            print(f"\nAnswer: {message.content}")
            return message.content

        for tool_call in message.tool_calls:
            args = json.loads(tool_call.function.arguments)
            print(f"\n  [Search] '{args['query']}'")

            result = search_knowledge(args["query"], collection)
            print(f"  [Found] {result[:150]}...")

            messages.append({
                "role": "tool",
                "tool_call_id": tool_call.id,
                "content": result
            })

    return "Could not find a complete answer."


# ============================================================
# Run the Example
# ============================================================

if __name__ == "__main__":
    # Setup
    collection = setup_knowledge_base()

    # Test queries
    queries = [
        "How do I get a refund for my subscription?",
        "What's the rate limit for the Pro plan?",
        "I'm getting a 403 error, what should I do?",
        "How much does the Basic plan cost per year with the annual discount?",
    ]

    for query in queries:
        print("\n" + "=" * 60)
        run_rag_agent(query, collection)
```

## Exercise

### Build a Documentation Agent with Advanced RAG

Create an agent that answers questions about a codebase using RAG:

1. **Indexing pipeline:**
   - Read Python files from a project directory
   - Chunk code files intelligently (by function/class, not arbitrary lines)
   - Embed and store in ChromaDB with metadata (filename, function name, line numbers)

2. **Agent tools:**
   - `search_code(query: str)` -- Semantic search across the codebase
   - `search_docs(query: str)` -- Search markdown/docstring documentation
   - `get_file(path: str)` -- Read a specific file (for when the agent needs full context)

3. **Advanced features:**
   - **Hybrid search**: Combine semantic search with keyword matching
   - **Re-ranking**: After retrieval, use the LLM to re-rank results by relevance
   - **Context window management**: If retrieved chunks are too large, summarize them

4. **Test with a real Python project** (or create a sample multi-file project)

5. **Evaluation:** For each query, check:
   - Did the agent find the right source file?
   - Is the answer factually correct based on the code?
   - Did it avoid hallucinating code that doesn't exist?

<details>
<summary>Hint</summary>
For code chunking, use Python's `ast` module to parse files and extract functions/classes as natural chunks. Store metadata like `{"filename": "app.py", "type": "function", "name": "process_order", "line_start": 45, "line_end": 78}`. For hybrid search, run both ChromaDB vector search and a simple keyword search, then merge the results. For re-ranking, ask the LLM "Given the query X, which of these chunks is most relevant?" and sort by its assessment.
</details>

## What's Next

Now that your agents can access knowledge bases, the next topic covers how to evaluate and test agent systems -- ensuring they work reliably before deployment.
