"""
桥接层 - RAG MCP 客户端
连接 rag_engine 的 MCP Server，提供 RAG 知识检索能力
"""
import asyncio
import json
import logging
import os
import subprocess
import sys
from pathlib import Path
from typing import Optional, Dict, List, Any

logger = logging.getLogger(__name__)

# 默认的 RAG 引擎路径（相对于当前项目根目录）
DEFAULT_RAG_ENGINE_DIR = str(Path(__file__).resolve().parent.parent / "rag_engine")


class RagMCPClient:
    """
    RAG MCP 客户端
    
    通过 stdio 启动 RAG 引擎的 MCP Server，通过 JSON-RPC 调用其工具。
    封装了连接管理、工具调用和结果解析。
    
    用法:
        client = RagMCPClient()
        await client.start()
        result = await client.query_knowledge_hub("什么是混合检索?")
        await client.stop()
    """

    def __init__(self, rag_engine_dir: str = DEFAULT_RAG_ENGINE_DIR):
        self.rag_engine_dir = rag_engine_dir
        self.process: Optional[subprocess.Popen] = None
        self._request_id = 0

    async def start(self):
        """启动 RAG 引擎的 MCP Server 进程"""
        logger.info("正在启动 RAG 引擎 MCP Server...")

        env = os.environ.copy()
        env.setdefault("PYTHONIOENCODING", "utf-8")
        
        self.process = subprocess.Popen(
            [sys.executable, "-m", "src.mcp_server.server"],
            cwd=self.rag_engine_dir,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
        )
        
        # 等待进程启动
        await asyncio.sleep(0.5)
        
        # 发送初始化请求
        init_result = await self._send_request("initialize", {
            "protocolVersion": "0.1.0",
            "capabilities": {},
            "clientInfo": {"name": "agent-engine", "version": "0.1.0"}
        })
        
        if "error" in init_result:
            logger.warning(f"MCP 初始化返回错误: {init_result['error']}")
            raise RuntimeError(f"MCP 初始化失败: {init_result['error']}")
        
        logger.info("RAG 引擎 MCP Server 连接成功")
        return self

    async def stop(self):
        """关闭 RAG 引擎 MCP Server"""
        if self.process:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
            self.process = None
            logger.info("RAG 引擎 MCP Server 已关闭")

    async def query_knowledge_hub(self, query: str, top_k: int = 5, collection: Optional[str] = None) -> str:
        """
        查询知识库
        
        Args:
            query: 搜索查询
            top_k: 返回结果数量
            collection: 限定集合名称（可选）
            
        Returns:
            格式化的检索结果
        """
        params = {"query": query, "top_k": top_k}
        if collection:
            params["collection"] = collection
        
        result = await self._send_request("tools/call", {
            "name": "query_knowledge_hub",
            "arguments": params,
        })
        
        if "error" in result:
            return f"[RAG 查询错误] {result['error']}"
        
        content = result.get("result", {}).get("content", [{}])
        if content:
            return content[0].get("text", str(content))
        return str(result)

    async def list_collections(self) -> List[str]:
        """列出知识库中的所有集合"""
        result = await self._send_request("tools/call", {
            "name": "list_collections",
            "arguments": {},
        })
        
        if "error" in result:
            return []
        
        content = result.get("result", {}).get("content", [{}])
        if content:
            text = content[0].get("text", "[]")
            try:
                return json.loads(text)
            except (json.JSONDecodeError, TypeError):
                return [text]
        return []

    async def _send_request(self, method: str, params: dict) -> dict:
        """发送 JSON-RPC 请求到 MCP Server"""
        if not self.process or not self.process.stdin:
            raise RuntimeError("MCP Server 未启动，请先调用 start()")
        
        self._request_id += 1
        request = {
            "jsonrpc": "2.0",
            "id": self._request_id,
            "method": method,
            "params": params,
        }
        
        request_str = json.dumps(request) + "\n"
        self.process.stdin.write(request_str)
        self.process.stdin.flush()
        
        # 读取响应
        response_line = self.process.stdout.readline()
        if not response_line:
            return {"error": "MCP Server 无响应"}
        
        try:
            return json.loads(response_line)
        except json.JSONDecodeError as e:
            return {"error": f"解析 MCP 响应失败: {e}", "raw": response_line}
