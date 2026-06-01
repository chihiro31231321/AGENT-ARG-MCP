# Legacy Agent Memory

This directory is kept for compatibility with the original Agent engine.

In the official Agent-RAG-MCP fusion architecture, this directory is not the
knowledge-base backend. Knowledge retrieval is provided by `rag_engine` and
exposed to the Agent through the bridge-layer tools:

- `query_knowledge`
- `list_knowledge_collections`

The Agent side should focus on reasoning, tool orchestration, local code
context, notes, and task state. Document ingestion, vector search, BM25, RRF
fusion, reranking, citations, traces, and dashboard views belong to
`rag_engine`.
