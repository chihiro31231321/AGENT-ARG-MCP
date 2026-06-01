"""
桥接层 - RAG 工具适配器
将 RAG MCP 客户端包装成 agent_engine 可用的 Tool 对象

这样 Agent 就能像调用普通工具一样调用 RAG 知识库查询：
    tool_registry.get_tool("query_knowledge")
    result = tool_registry.execute_tool("query_knowledge", "什么是混合检索?")
"""
import asyncio
from typing import Dict, Any, Optional

# 尝试从 agent_engine 导入 Tool 基类
try:
    from tools.base import Tool, ToolParameter
    HAS_AGENT_TOOLS = True
except ImportError:
    HAS_AGENT_TOOLS = False
    # 降级：自己定义简单的 Tool 接口
    class Tool:
        def __init__(self, name: str, description: str = ""):
            self.name = name
            self.description = description
    class ToolParameter:
        def __init__(self, name: str, type: str, description: str, required: bool = True):
            self.name = name
            self.type = type
            self.description = description
            self.required = required

from .mcp_client import RagMCPClient


class RAGKnowledgeTool(Tool):
    """
    RAG 知识库查询工具
    
    将 rag_engine 的 query_knowledge_hub 包装成 agent_engine 可用的 Tool。
    Agent 调用时只需输入查询文本，即可从知识库检索相关内容。
    
    使用方式:
        rag_tool = RAGKnowledgeTool(client)
        tool_registry.register_tool(rag_tool)
    """

    def __init__(self, mcp_client: RagMCPClient):
        super().__init__(
            name="query_knowledge",
            description="从知识库中检索与查询最相关的文档片段。"
                       "当你需要查找技术文档、代码示例、设计模式、最佳实践时使用此工具。"
                       "输入你想要了解的完整问题或关键词。"
        )
        self._client = mcp_client
        self._parameters = [
            ToolParameter(
                name="query",
                type="string",
                description="搜索查询，完整描述你想找的内容",
                required=True,
            ),
        ]

    def get_parameters(self):
        return self._parameters

    def run(self, parameters: Dict[str, Any]) -> str:
        """执行 RAG 检索"""
        query = parameters.get("query", "")
        if not query:
            return "错误：请提供查询内容"
        
        try:
            # 在事件循环中运行异步查询
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            try:
                result = loop.run_until_complete(
                    self._client.query_knowledge_hub(query)
                )
                return result
            finally:
                loop.close()
        except Exception as e:
            return f"RAG 查询失败: {e}"


class RAGCollectionListTool(Tool):
    """列出知识库中所有文档集合的工具"""

    def __init__(self, mcp_client: RagMCPClient):
        super().__init__(
            name="list_knowledge_collections",
            description="列出知识库中所有文档集合。用于查看当前有哪些可用的知识库。"
        )
        self._client = mcp_client
        self._parameters = []

    def get_parameters(self):
        return self._parameters

    def run(self, parameters: Dict[str, Any]) -> str:
        try:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            try:
                collections = loop.run_until_complete(
                    self._client.list_collections()
                )
                if collections:
                    return "可用知识库集合:\n" + "\n".join(f"  - {c}" for c in collections)
                return "当前没有已索引的知识库。请先用 ingestion 管道导入文档。"
            finally:
                loop.close()
        except Exception as e:
            return f"列表获取失败: {e}"


def register_rag_tools(tool_registry, mcp_client: RagMCPClient):
    """
    便捷函数：将 RAG 工具一次性注册到 agent_engine 的工具注册表
    
    用法:
        from bridge.rag_tool_adapter import register_rag_tools
        register_rag_tools(tool_registry, mcp_client)
    """
    from tools.registry import ToolRegistry
    
    if not isinstance(tool_registry, ToolRegistry):
        raise TypeError("tool_registry 必须是 ToolRegistry 实例")
    
    rag_tool = RAGKnowledgeTool(mcp_client)
    list_tool = RAGCollectionListTool(mcp_client)
    
    tool_registry.register_tool(rag_tool)
    tool_registry.register_tool(list_tool)
    
    print("✅ RAG 工具已注册到 Agent 工具注册表")
    print(f"   - {rag_tool.name}: {rag_tool.description[:40]}...")
    print(f"   - {list_tool.name}: {list_tool.description[:40]}...")
    return tool_registry
