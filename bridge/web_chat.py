"""Streamlit web chat for the Agent + RAG integration.

Run from the project root:
    streamlit run bridge/web_chat.py
"""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path
from typing import Any, Optional

import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parent.parent
AGENT_ENGINE_DIR = PROJECT_ROOT / "agent_engine"
RAG_ENGINE_DIR = PROJECT_ROOT / "rag_engine"

for path in (PROJECT_ROOT, AGENT_ENGINE_DIR, RAG_ENGINE_DIR):
    path_str = str(path)
    if path_str not in sys.path:
        sys.path.insert(0, path_str)


def _bootstrap_agent_llm_env_from_rag_settings() -> None:
    """Fill Agent LLM env vars from rag_engine settings when possible.

    The Agent engine reads LLM settings from environment variables, while the
    RAG engine reads config/settings.yaml. For the demo UI, sharing the same
    DeepSeek config avoids asking users to configure the same key twice.
    """
    if os.getenv("DEEPSEEK_API_KEY") and os.getenv("LLM_MODEL_ID"):
        return

    try:
        from rag_engine.src.core.settings import load_settings

        settings = load_settings(str(RAG_ENGINE_DIR / "config" / "settings.yaml"))
    except Exception:
        return

    provider = (settings.llm.provider or "").lower()
    if provider != "deepseek":
        return

    if settings.llm.api_key and not os.getenv("DEEPSEEK_API_KEY"):
        os.environ["DEEPSEEK_API_KEY"] = settings.llm.api_key
    if settings.llm.model and not os.getenv("LLM_MODEL_ID"):
        os.environ["LLM_MODEL_ID"] = settings.llm.model


_bootstrap_agent_llm_env_from_rag_settings()


def _run_async(coro: Any) -> Any:
    """Run an async MCP client call from Streamlit's synchronous context."""
    loop = asyncio.new_event_loop()
    try:
        asyncio.set_event_loop(loop)
        return loop.run_until_complete(coro)
    finally:
        loop.close()
        asyncio.set_event_loop(None)


def _get_mcp_client():
    return st.session_state.get("mcp_client")


def _start_mcp_client() -> tuple[bool, str]:
    if _get_mcp_client() is not None:
        return True, "RAG MCP server is already running."

    from bridge.mcp_client import RagMCPClient

    client = RagMCPClient(rag_engine_dir=str(RAG_ENGINE_DIR))
    try:
        _run_async(client.start())
    except Exception as exc:
        st.session_state["mcp_client"] = None
        return False, f"Failed to start RAG MCP server: {exc}"

    st.session_state["mcp_client"] = client
    return True, "RAG MCP server started."


def _stop_mcp_client() -> str:
    client = _get_mcp_client()
    if client is None:
        return "RAG MCP server is not running."

    try:
        _run_async(client.stop())
    finally:
        st.session_state["mcp_client"] = None
        st.session_state["agent"] = None
    return "RAG MCP server stopped."


def _create_agent(paradigm: str):
    from bridge.fusion_agent import create_fusion_agent

    client = _get_mcp_client()
    if client is None:
        raise RuntimeError("Start the RAG MCP server before creating an Agent.")

    return create_fusion_agent(paradigm=paradigm, mcp_client=client, qa_mode=True)


def _get_or_create_agent(paradigm: str):
    cached = st.session_state.get("agent")
    cached_paradigm = st.session_state.get("agent_paradigm")
    if cached is not None and cached_paradigm == paradigm:
        return cached

    agent = _create_agent(paradigm)
    st.session_state["agent"] = agent
    st.session_state["agent_paradigm"] = paradigm
    return agent


def _direct_rag_query(query: str, top_k: int, collection: Optional[str]) -> str:
    client = _get_mcp_client()
    if client is None:
        ok, message = _start_mcp_client()
        if not ok:
            return message
        client = _get_mcp_client()

    return _run_async(
        client.query_knowledge_hub(
            query=query,
            top_k=top_k,
            collection=collection or None,
        )
    )


def _agent_query(query: str, paradigm: str) -> str:
    if _get_mcp_client() is None:
        ok, message = _start_mcp_client()
        if not ok:
            return message

    try:
        agent = _get_or_create_agent(paradigm)
    except Exception as exc:
        return f"Agent initialization failed: {exc}"

    try:
        return agent.run(query)
    except Exception as exc:
        return f"Agent run failed: {exc}"


def _langgraph_query(query: str, top_k: int, collection: Optional[str]) -> str:
    if _get_mcp_client() is None:
        ok, message = _start_mcp_client()
        if not ok:
            return message

    try:
        from bridge.langgraph_agent import LangGraphRAGAgent, LangGraphAgentUnavailable

        agent = st.session_state.get("langgraph_agent")
        if agent is None:
            agent = LangGraphRAGAgent(_get_mcp_client())
            st.session_state["langgraph_agent"] = agent
        return agent.run(query, top_k=top_k, collection=collection)
    except LangGraphAgentUnavailable as exc:
        return (
            f"LangGraph Agent is unavailable: {exc}\n\n"
            "Install optional dependencies:\n\n"
            "```powershell\n"
            "pip install langgraph langchain-core -i https://pypi.tuna.tsinghua.edu.cn/simple --trusted-host pypi.tuna.tsinghua.edu.cn\n"
            "```"
        )
    except Exception as exc:
        return f"LangGraph Agent run failed: {exc}"


def _render_sidebar() -> tuple[str, str, int, str]:
    st.sidebar.title("Agent-RAG Console")

    mode = st.sidebar.radio(
        "Query mode",
        ["Direct RAG", "Agent + RAG", "LangGraph Agent"],
        help=(
            "Direct RAG calls the knowledge base tool. "
            "Agent + RAG uses the custom ReAct Agent. "
            "LangGraph Agent uses a LangGraph retrieve -> generate workflow."
        ),
    )

    paradigm = st.sidebar.selectbox(
        "Agent paradigm",
        ["react", "simple", "plan_solve", "reflection"],
        disabled=mode != "Agent + RAG",
    )

    top_k = st.sidebar.slider("RAG top_k", min_value=1, max_value=20, value=5)
    collection = st.sidebar.text_input("Collection", value="default").strip()

    st.sidebar.divider()
    running = _get_mcp_client() is not None
    st.sidebar.caption(f"RAG MCP server: {'running' if running else 'stopped'}")

    col_start, col_stop = st.sidebar.columns(2)
    with col_start:
        if st.button("Start", use_container_width=True):
            ok, message = _start_mcp_client()
            (st.sidebar.success if ok else st.sidebar.error)(message)
    with col_stop:
        if st.button("Stop", use_container_width=True):
            st.sidebar.info(_stop_mcp_client())

    st.sidebar.divider()
    st.sidebar.caption("LLM environment")
    st.sidebar.code(
        "\n".join(
            [
                f"LLM_MODEL_ID={os.getenv('LLM_MODEL_ID', '')}",
                f"LLM_BASE_URL={os.getenv('LLM_BASE_URL', '')}",
                "OPENAI_API_KEY=" + ("set" if os.getenv("OPENAI_API_KEY") else ""),
                "DEEPSEEK_API_KEY=" + ("set" if os.getenv("DEEPSEEK_API_KEY") else ""),
            ]
        )
    )

    return mode, paradigm, top_k, collection


def main() -> None:
    st.set_page_config(
        page_title="Agent-RAG Web Chat",
        page_icon="AR",
        layout="wide",
    )

    if "messages" not in st.session_state:
        st.session_state["messages"] = [
            {
                "role": "assistant",
                "content": "Ask a question about your indexed documents. Start with Direct RAG to verify retrieval, then switch to Agent + RAG for tool-using reasoning.",
            }
        ]

    mode, paradigm, top_k, collection = _render_sidebar()

    st.title("Agent-RAG Web Chat")
    st.caption("A Streamlit interface for querying the RAG knowledge base directly or through the Agent bridge.")

    for message in st.session_state["messages"]:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    prompt = st.chat_input("Ask about your knowledge base")
    if not prompt:
        return

    st.session_state["messages"].append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            if mode == "Direct RAG":
                answer = _direct_rag_query(prompt, top_k=top_k, collection=collection)
            elif mode == "LangGraph Agent":
                answer = _langgraph_query(prompt, top_k=top_k, collection=collection)
            else:
                answer = _agent_query(prompt, paradigm=paradigm)
        st.markdown(answer)

    st.session_state["messages"].append({"role": "assistant", "content": answer})


if __name__ == "__main__":
    main()
