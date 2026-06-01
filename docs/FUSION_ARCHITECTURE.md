# Agent-RAG-MCP Fusion Architecture

This project uses a service-oriented fusion architecture:

```text
User / Web Chat / CLI
        |
        v
agent_engine
Reasoning, ReAct loop, planning, local tools
        |
        v
bridge
MCP client + Agent Tool adapter
        |
        v
rag_engine
Document ingestion, hybrid retrieval, reranking, citations, traces
```

## Responsibility Split

### agent_engine

The Agent layer is responsible for:

- Choosing when to use tools
- Running ReAct / Plan-and-Solve / Reflection style reasoning
- Reading local code context through terminal/context tools
- Managing notes and task state
- Producing final user-facing answers

It is not the official knowledge-base backend in this fused project.

### rag_engine

The RAG layer is the single official knowledge-base backend. It owns:

- Document ingestion
- Chunking and embedding
- Dense vector retrieval
- BM25 sparse retrieval
- RRF fusion
- Optional reranking
- Citation-ready responses
- Query and ingestion traces
- Streamlit observability dashboard

### bridge

The bridge layer connects both sides:

- `mcp_client.py` starts and calls the RAG MCP server over stdio.
- `rag_tool_adapter.py` wraps RAG MCP tools as Agent tools.
- `fusion_agent.py` creates Agents with RAG tools registered.
- `langgraph_agent.py` provides an optional LangGraph workflow Agent.
- `web_chat.py` provides the official demo UI.

## Official Tool Path

Knowledge-base queries should go through:

```text
query_knowledge
  -> bridge.rag_tool_adapter.RAGKnowledgeTool
  -> bridge.mcp_client.RagMCPClient
  -> rag_engine.src.mcp_server.tools.query_knowledge_hub
  -> HybridSearch / Reranker / ResponseBuilder
```

The old `agent_engine/memory` package is retained as legacy code for reference
and compatibility, but it is not used as the formal RAG backend.

## LangGraph Multi-Agent Mode

The Web Chat also supports a LangGraph-based multi-agent path:

```text
question
  -> Router Agent
  -> RAG Agent or General Agent
  -> Verifier Agent
  -> Final node
```

The RAG Agent uses a LangChain Core `StructuredTool` named `query_knowledge`,
which calls the same MCP bridge and independent RAG Engine. This mode
demonstrates multi-agent orchestration with a mainstream Agent framework while
keeping the custom ReAct Agent available for comparison.
