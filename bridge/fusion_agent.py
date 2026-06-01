"""Factory helpers for the official Agent + RAG fusion mode.

The fusion architecture keeps responsibilities separated:

- agent_engine: reasoning, tool selection, and user interaction
- rag_engine: the only knowledge-base/RAG backend
- bridge: MCP client plus Tool adapter
"""

from __future__ import annotations

from typing import Optional

from bridge.mcp_client import RagMCPClient
from bridge.rag_tool_adapter import register_rag_tools


SUPPORTED_PARADIGMS = ("simple", "react", "plan_solve", "reflection")


FUSION_REACT_PROMPT = """你是一个 Agent-RAG-MCP 智能问答助手。你可以通过工具查询知识库，然后给出清晰答案。

## 可用工具
{tools}

## 工具选择
- 需要查询文档库、知识库、资料内容时，优先使用 `query_knowledge`。
- 需要查看当前有哪些知识库集合时，使用 `list_knowledge_collections`。
- 如果知识库没有相关内容，请基于已有常识简要回答，并说明“知识库未命中”。

## 严格输出格式
每次回复必须只有下面两行：
Thought: <简短思考>
Action: <工具调用或结束>

Action 只能是以下格式之一：
- query_knowledge[{{"query":"你的检索问题"}}]
- list_knowledge_collections[]
- Finish[最终答案]

不要使用 search、terminal、memory、note、todo。
不要输出 Markdown 标题作为 Action。

## 当前问题
Question: {question}

## 执行历史
{history}
"""


def create_fusion_agent(
    paradigm: str = "react",
    mcp_client: Optional[RagMCPClient] = None,
    qa_mode: bool = False,
):
    """Create an Agent configured for the official fusion architecture.

    Args:
        paradigm: Agent pattern to use.
        mcp_client: Running RAG MCP client. When provided, RAG tools are
            registered as the only knowledge-base retrieval path.

    Returns:
        Configured agent instance.
    """
    from bridge.agent_with_rag import _create_agent

    if paradigm not in SUPPORTED_PARADIGMS:
        raise ValueError(f"Unsupported agent paradigm: {paradigm}")

    agent = _create_agent(paradigm, mcp_client)
    if agent is None:
        raise RuntimeError("Agent creation failed. Check agent_engine imports and LLM config.")

    if mcp_client is not None:
        register_rag_tools(agent.tool_registry, mcp_client)

    if qa_mode and paradigm == "react" and hasattr(agent, "prompt_template"):
        agent.prompt_template = FUSION_REACT_PROMPT
        agent.max_steps = min(getattr(agent, "max_steps", 6), 6)

    return agent
