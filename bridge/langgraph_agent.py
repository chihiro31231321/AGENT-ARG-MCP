"""LangGraph multi-agent workflow for Agent-RAG-MCP.

This module adds a framework-based Agent path beside the custom ReAct Agent.
It demonstrates a small multi-agent collaboration graph:

    router -> rag_agent/general_agent -> verifier -> final

Roles:
- Router Agent: decides whether the question should use the knowledge base.
- RAG Agent: retrieves from the independent RAG Engine through MCP and answers.
- General Agent: answers directly when the question is not knowledge-base related.
- Verifier Agent: checks whether the answer is grounded enough.

LangChain Core is used to wrap the RAG MCP call as a StructuredTool.
LangGraph is used to orchestrate state transitions.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any, Literal, Optional, TypedDict

from bridge.mcp_client import RagMCPClient


class LangGraphAgentUnavailable(RuntimeError):
    """Raised when LangGraph/LangChain dependencies are not installed."""


Route = Literal["rag", "general"]


class MultiAgentState(TypedDict, total=False):
    """State shared by LangGraph nodes."""

    question: str
    collection: str
    top_k: int
    route: Route
    route_reason: str
    retrieved_context: str
    draft_answer: str
    verification: str
    answer: str
    error: str


def _run_async(coro: Any) -> Any:
    """Run async MCP calls from synchronous LangGraph nodes."""
    loop = asyncio.new_event_loop()
    try:
        asyncio.set_event_loop(loop)
        return loop.run_until_complete(coro)
    finally:
        loop.close()
        asyncio.set_event_loop(None)


def _extract_json_object(text: str) -> dict[str, Any]:
    """Best-effort extraction of a JSON object from an LLM response."""
    raw = (text or "").strip()
    if raw.startswith("```"):
        raw = raw.strip("`").strip()
        if raw.lower().startswith("json"):
            raw = raw[4:].strip()

    start = raw.find("{")
    end = raw.rfind("}")
    if start >= 0 and end > start:
        raw = raw[start : end + 1]

    try:
        obj = json.loads(raw)
        return obj if isinstance(obj, dict) else {}
    except Exception:
        return {}


class LangGraphRAGAgent:
    """LangGraph multi-agent implementation sharing the same RAG backend."""

    def __init__(self, mcp_client: RagMCPClient):
        self.mcp_client = mcp_client
        self.query_tool = self._build_query_tool()
        self.graph = self._build_graph()

    def _build_query_tool(self):
        try:
            from langchain_core.tools import StructuredTool
        except ImportError as e:
            raise LangGraphAgentUnavailable(
                "langchain-core is required. Install with: pip install langchain-core"
            ) from e

        def query_knowledge(query: str, top_k: int = 5, collection: str = "default") -> str:
            """Query the independent RAG Engine knowledge base through MCP."""
            return _run_async(
                self.mcp_client.query_knowledge_hub(
                    query=query,
                    top_k=top_k,
                    collection=collection or None,
                )
            )

        return StructuredTool.from_function(
            func=query_knowledge,
            name="query_knowledge",
            description=(
                "Query the independent RAG Engine knowledge base through MCP. "
                "Use it for indexed documents, game guides, technical docs, and domain knowledge."
            ),
        )

    def _build_graph(self):
        try:
            from langgraph.graph import END, START, StateGraph
        except ImportError as e:
            raise LangGraphAgentUnavailable(
                "langgraph is required. Install with: pip install langgraph"
            ) from e

        graph = StateGraph(MultiAgentState)
        graph.add_node("router", self._router_node)
        graph.add_node("rag_agent", self._rag_agent_node)
        graph.add_node("general_agent", self._general_agent_node)
        graph.add_node("verifier", self._verifier_node)
        graph.add_node("final", self._final_node)

        graph.add_edge(START, "router")
        graph.add_conditional_edges(
            "router",
            self._route_after_router,
            {
                "rag": "rag_agent",
                "general": "general_agent",
            },
        )
        graph.add_edge("rag_agent", "verifier")
        graph.add_edge("general_agent", "verifier")
        graph.add_edge("verifier", "final")
        graph.add_edge("final", END)
        return graph.compile()

    def _llm(self):
        from core.llm import HelloAgentsLLM

        return HelloAgentsLLM()

    def _router_node(self, state: MultiAgentState) -> MultiAgentState:
        """Router Agent: choose RAG or general branch."""
        question = state["question"]
        prompt = (
            "你是 Router Agent。判断用户问题是否需要查询项目知识库/RAG。\n"
            "如果问题询问文档、攻略、知识库内容、游戏玩法、项目资料、技术资料，选择 rag。\n"
            "如果只是闲聊、翻译、简单常识或无需知识库的问题，选择 general。\n\n"
            "只输出 JSON，不要输出其他文字：\n"
            "{\"route\":\"rag|general\",\"reason\":\"一句话理由\"}\n\n"
            f"用户问题：{question}"
        )

        try:
            content = self._llm().invoke([{"role": "user", "content": prompt}], max_tokens=160)
            obj = _extract_json_object(content)
            route = obj.get("route", "rag")
            if route not in {"rag", "general"}:
                route = "rag"
            reason = obj.get("reason", "default route")
            return {"route": route, "route_reason": str(reason)}
        except Exception as exc:
            return {"route": "rag", "route_reason": f"router fallback: {exc}"}

    def _route_after_router(self, state: MultiAgentState) -> str:
        return state.get("route", "rag")

    def _rag_agent_node(self, state: MultiAgentState) -> MultiAgentState:
        """RAG Agent: retrieve context, then draft a grounded answer."""
        question = state["question"]
        top_k = int(state.get("top_k", 5))
        collection = state.get("collection", "default")

        try:
            context = self.query_tool.invoke(
                {
                    "query": question,
                    "top_k": top_k,
                    "collection": collection,
                }
            )
        except Exception as exc:
            return {
                "error": f"RAG retrieval failed: {exc}",
                "retrieved_context": "",
                "draft_answer": "",
            }

        prompt = (
            "你是 RAG Agent。请基于知识库检索结果回答用户问题。\n"
            "要求：\n"
            "1. 优先依据检索结果，不要编造。\n"
            "2. 如果检索结果为空或无关，明确说明知识库未命中。\n"
            "3. 用中文回答，结构清晰。\n\n"
            f"用户问题：{question}\n\n"
            f"知识库检索结果：\n{context}"
        )
        try:
            draft = self._llm().invoke([{"role": "user", "content": prompt}])
        except Exception as exc:
            draft = f"RAG Agent generation failed: {exc}"

        return {"retrieved_context": context, "draft_answer": draft}

    def _general_agent_node(self, state: MultiAgentState) -> MultiAgentState:
        """General Agent: answer without RAG retrieval."""
        question = state["question"]
        prompt = (
            "你是 General Agent。用户问题不需要查询知识库。"
            "请直接、简洁、准确地用中文回答。\n\n"
            f"用户问题：{question}"
        )
        try:
            draft = self._llm().invoke([{"role": "user", "content": prompt}])
        except Exception as exc:
            draft = f"General Agent generation failed: {exc}"
        return {"draft_answer": draft, "retrieved_context": ""}

    def _verifier_node(self, state: MultiAgentState) -> MultiAgentState:
        """Verifier Agent: check grounding and answer quality."""
        if state.get("error"):
            return {"verification": "failed: upstream error"}

        question = state["question"]
        draft = state.get("draft_answer", "")
        context = state.get("retrieved_context", "")
        route = state.get("route", "rag")

        prompt = (
            "你是 Verifier Agent。请检查答案是否回答了问题，以及是否符合路由策略。\n"
            "如果 route=rag，答案应尽量基于检索结果；如果检索结果无关，答案应说明知识库未命中。\n"
            "输出 JSON：{\"passed\": true/false, \"feedback\": \"一句话反馈\"}\n\n"
            f"route: {route}\n"
            f"用户问题：{question}\n\n"
            f"检索结果：\n{context}\n\n"
            f"草稿答案：\n{draft}"
        )

        try:
            content = self._llm().invoke([{"role": "user", "content": prompt}], max_tokens=220)
            obj = _extract_json_object(content)
            passed = obj.get("passed", True)
            feedback = obj.get("feedback", "verified")
            return {"verification": f"passed={bool(passed)}; {feedback}"}
        except Exception as exc:
            return {"verification": f"verifier fallback: {exc}"}

    def _final_node(self, state: MultiAgentState) -> MultiAgentState:
        """Final node: package the final answer with a compact trace."""
        if state.get("error"):
            return {"answer": state["error"]}

        route = state.get("route", "rag")
        reason = state.get("route_reason", "")
        verification = state.get("verification", "")
        draft = state.get("draft_answer", "")

        answer = (
            f"{draft}\n\n"
            "---\n"
            f"LangGraph trace: router={route}; reason={reason}; verifier={verification}"
        )
        return {"answer": answer}

    def run(self, question: str, top_k: int = 5, collection: Optional[str] = "default") -> str:
        """Run the multi-agent LangGraph workflow."""
        result = self.graph.invoke(
            {
                "question": question,
                "top_k": top_k,
                "collection": collection or "default",
            }
        )
        return result.get("answer") or result.get("error") or "No answer generated."
