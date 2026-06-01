"""
桥接层 - Agent+RAG 统一入口

一个预配置好的 Agent+RAG 集成入口脚本。
同时启动 rag_engine 的 MCP Server，并将 RAG 工具注册到 Agent。

用法:
    # 简单模式：直接运行
    python bridge/agent_with_rag.py
    
    # 指定 Agent 范式
    python bridge/agent_with_rag.py --paradigm react
    
    # 指定查询
    python bridge/agent_with_rag.py --query "什么是混合检索？"
"""
import argparse
import asyncio
import logging
import sys
import os
from pathlib import Path

# 将项目根目录加入 sys.path
PROJECT_ROOT = str(Path(__file__).resolve().parent.parent)
sys.path.insert(0, PROJECT_ROOT)
sys.path.insert(0, os.path.join(PROJECT_ROOT, "agent_engine"))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def _bootstrap_agent_llm_env_from_rag_settings() -> None:
    """Fill Agent LLM env vars from rag_engine settings when possible."""
    if os.getenv("DEEPSEEK_API_KEY") and os.getenv("LLM_MODEL_ID"):
        return

    try:
        sys.path.insert(0, os.path.join(PROJECT_ROOT, "rag_engine"))
        from rag_engine.src.core.settings import load_settings

        settings = load_settings(os.path.join(PROJECT_ROOT, "rag_engine", "config", "settings.yaml"))
    except Exception:
        return

    if (settings.llm.provider or "").lower() != "deepseek":
        return

    if settings.llm.api_key and not os.getenv("DEEPSEEK_API_KEY"):
        os.environ["DEEPSEEK_API_KEY"] = settings.llm.api_key
    if settings.llm.model and not os.getenv("LLM_MODEL_ID"):
        os.environ["LLM_MODEL_ID"] = settings.llm.model


_bootstrap_agent_llm_env_from_rag_settings()


def main():
    parser = argparse.ArgumentParser(description="Agent+RAG 融合系统入口")
    parser.add_argument("--paradigm", choices=["simple", "react", "plan_solve", "reflection"],
                       default="react", help="Agent 范式 (默认: react)")
    parser.add_argument("--query", "-q", default=None,
                       help="直接传入查询，不进入交互模式")
    parser.add_argument("--start-rag", dest="start_rag", action="store_true", default=True,
                       help="自动启动 RAG 引擎（默认开启）")
    parser.add_argument("--no-start-rag", dest="start_rag", action="store_false",
                       help="不启动 RAG 引擎，仅运行 Agent")
    args = parser.parse_args()
    
    print("=" * 60)
    print("  Agent + RAG + MCP 融合系统")
    print(f"  Agent 范式: {args.paradigm}")
    print(f"  RAG 引擎:   {'已启用' if args.start_rag else '未启用'}")
    print("=" * 60)
    
    # 1. 启动 RAG 引擎 MCP Server
    mcp_client = None
    if args.start_rag:
        print("\n[1/3] 启动 RAG 引擎...")
        from bridge.mcp_client import RagMCPClient
        mcp_client = RagMCPClient()
        
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(mcp_client.start())
            print("✅ RAG 引擎已启动")
        except Exception as e:
            print(f"⚠️ RAG 引擎启动失败: {e}")
            print("   进入纯 Agent 模式（无 RAG 能力）")
            mcp_client = None
        finally:
            loop.close()
    
    # 2. 创建 Agent
    print(f"\n[2/3] 创建 {args.paradigm} 范式 Agent...")
    try:
        from bridge.fusion_agent import create_fusion_agent
        agent = create_fusion_agent(args.paradigm, mcp_client)
    except Exception as e:
        logger.error(f"Agent 创建失败: {e}")
        sys.exit(1)
    print(f"✅ {args.paradigm} Agent 创建完成")
    
    # 3. RAG 工具已由 fusion_agent 统一注册
    if mcp_client:
        print("\n[3/3] RAG 工具已注册到 Agent")
    
    print("\n" + "=" * 60)
    print("  🚀 系统就绪！")
    print("=" * 60)
    
    # 4. 执行查询
    if args.query:
        print(f"\n执行查询: {args.query}\n")
        result = agent.run(args.query)
        print(f"\nAgent 回复:\n{result}")
    else:
        _run_interactive(agent, mcp_client)
    
    # 5. 清理
    if mcp_client:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(mcp_client.stop())
        except:
            pass
        finally:
            loop.close()


def _create_agent(paradigm: str, mcp_client=None):
    """根据范式名称创建对应的 Agent 实例"""
    try:
        if paradigm == "simple":
            from agents.simple_agent import SimpleAgent
            from core.llm import HelloAgentsLLM
            agent = SimpleAgent(name="SmartCoder", llm=HelloAgentsLLM())
            return agent
        
        elif paradigm == "react":
            from agents.react_agent import ReActAgent
            from core.llm import HelloAgentsLLM
            from tools.registry import ToolRegistry
            agent = ReActAgent(name="SmartCoder", llm=HelloAgentsLLM(), max_steps=10)
            # 注册基础工具
            _register_basic_tools(agent)
            return agent
        
        elif paradigm == "plan_solve":
            from agents.plan_solve_agent import PlanSolveAgent
            from core.llm import HelloAgentsLLM
            agent = PlanSolveAgent(name="SmartCoder", llm=HelloAgentsLLM())
            _register_basic_tools(agent)
            return agent
        
        elif paradigm == "reflection":
            from agents.reflection_agent import ReflectionAgent
            from core.llm import HelloAgentsLLM
            agent = ReflectionAgent(name="SmartCoder", llm=HelloAgentsLLM())
            _register_basic_tools(agent)
            return agent
        
    except ImportError as e:
        logger.error(f"导入失败: {e}")
        logger.error("请确保 agent_engine 目录在 sys.path 中")
        return None


def _register_basic_tools(agent):
    """注册基础工具（文件读写、Shell等）"""
    try:
        from tools.registry import ToolRegistry
        # 如果 agent 已经有 tool_registry 就用它，否则创建一个
        if not hasattr(agent, 'tool_registry') or agent.tool_registry is None:
            agent.tool_registry = ToolRegistry()
        
        # 注册终端工具
        try:
            from tools.builtin.terminal_tool import TerminalTool
            agent.tool_registry.register_tool(TerminalTool())
        except ImportError:
            pass
        
        # 注册搜索工具
        try:
            from tools.builtin.search import SearchTool
            agent.tool_registry.register_tool(SearchTool())
        except ImportError:
            pass
            
        logger.info("基础工具注册完成")
    except Exception as e:
        logger.warning(f"基础工具注册失败: {e}")


def _run_interactive(agent, mcp_client):
    """进入交互式对话模式"""
    print("\n进入交互模式（输入 'quit' 退出, 'help' 查看命令）\n")
    
    while True:
        try:
            user_input = input("\n>>> ")
        except (EOFError, KeyboardInterrupt):
            print("\n再见！")
            break
        
        if user_input.lower() in ("quit", "exit", "q"):
            print("再见！")
            break
        
        if user_input.lower() == "help":
            print("\n可用命令:")
            print("  quit         退出")
            print("  help         显示帮助")
            print("  rag <查询>   直接查询知识库")
            print("  其他输入      由 Agent 处理")
            continue
        
        if user_input.lower().startswith("rag "):
            query = user_input[4:]
            if mcp_client:
                loop = asyncio.new_event_loop()
                asyncio.set_event_loop(loop)
                try:
                    result = loop.run_until_complete(
                        mcp_client.query_knowledge_hub(query)
                    )
                    print(f"\n[RAG 检索结果]\n{result[:2000]}")
                except Exception as e:
                    print(f"[RAG 检索失败] {e}")
                finally:
                    loop.close()
            else:
                print("[RAG 未启动]")
            continue
        
        # 交给 Agent 处理
        print(f"\n[Agent] 正在处理...")
        try:
            result = agent.run(user_input)
            print(f"\n{result}")
        except Exception as e:
            print(f"[Agent 错误] {e}")


if __name__ == "__main__":
    main()
