"""
示例：使用 Agent + RAG 解决编码问题

演示 Agent 如何利用 RAG 知识库提升回答质量。
需要先向 rag_engine 导入一些技术文档作为知识库。
"""

import sys
import os
import asyncio
from pathlib import Path

# 将项目根目录和 agent_engine 加入 path
PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.join(PROJECT_ROOT, "agent_engine"))


def example_1_agent_rag_coding_question():
    """
    场景：Agent 回答一个编码问题，同时从 RAG 知识库检索最佳实践
    """
    print("=" * 60)
    print("示例1: Agent + RAG 回答编码问题")
    print("=" * 60)
    
    from core.llm import HelloAgentsLLM
    from agents.react_agent import ReActAgent
    from tools.registry import ToolRegistry
    from bridge.mcp_client import RagMCPClient
    from bridge.rag_tool_adapter import register_rag_tools
    
    # 1. 启动 RAG 引擎
    print("\n[1] 启动 RAG 引擎...")
    client = RagMCPClient()
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    loop.run_until_complete(client.start())
    
    # 2. 创建 Agent
    print("[2] 创建 ReAct Agent...")
    agent = ReActAgent(name="CodingAssistant", llm=HelloAgentsLLM(), max_steps=10)
    agent.tool_registry = ToolRegistry()
    
    # 3. 注册 RAG 工具
    print("[3] 注册 RAG 工具...")
    register_rag_tools(agent.tool_registry, client)
    
    # 4. 提问
    question = "如何在Python中实现一个高效的混合检索系统？"
    print(f"\n[4] 查询: {question}\n")
    result = agent.run(question)
    print(f"\n[Agent 回答]\n{result}")
    
    # 5. 清理
    loop.run_until_complete(client.stop())
    loop.close()


def example_2_rag_only_search():
    """
    场景：直接查询知识库（不经过 Agent），看 RAG 引擎本身的效果
    """
    print("=" * 60)
    print("示例2: 直接查询 RAG 知识库")
    print("=" * 60)
    
    from bridge.mcp_client import RagMCPClient
    
    client = RagMCPClient()
    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)
    
    try:
        loop.run_until_complete(client.start())
        print("\n知识库集合:")
        collections = loop.run_until_complete(client.list_collections())
        for c in collections:
            print(f"  - {c}")
        
        print("\n查询: 什么是RAG的混合检索?")
        result = loop.run_until_complete(
            client.query_knowledge_hub("什么是RAG的混合检索?")
        )
        print(f"\n结果:\n{result}")
    finally:
        loop.run_until_complete(client.stop())
        loop.close()


if __name__ == "__main__":
    example_1_agent_rag_coding_question()
