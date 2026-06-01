# Agent-RAG-MCP 融合项目

## 项目概述

本项目将**智能编码助手（Agent）**与**模块化RAG系统**通过 **MCP协议** 桥接，构建一个完整的 "Agent + RAG + MCP" 三位一体系统。

正式融合版采用职责分离架构：

- `agent_engine`：负责推理、工具调用、任务规划、本地代码上下文和交互。
- `rag_engine`：作为唯一正式知识库/RAG后端，负责文档摄取、混合检索、重排、引用和追踪。
- `bridge`：通过 MCP 将 RAG 能力包装成 Agent 工具。

详细设计见 [docs/FUSION_ARCHITECTURE.md](docs/FUSION_ARCHITECTURE.md)。

### 架构图

```
用户输入
    │
    ▼
┌─────────────────────────────────────────┐
│          Agent Engine (YYHDBL)          │
│                                         │
│  agents/      范式选择                   │
│  ├── simple_agent      (简单问答)        │
│  ├── react_agent       (推理+行动)       │
│  ├── plan_solve_agent  (先规划再执行)     │
│  └── reflection_agent  (自我反思)         │
│                                         │
│  tools/     MCP桥接 → rag_engine 调用    │
│  └── MCPTool → MCP Server               │
│                                         │
│  memory/   记忆系统                      │
│  └── qdrant_store     (向量存储)         │
└──────────────┬──────────────────────────┘
               │ MCP 协议 (stdio)
               ▼
┌─────────────────────────────────────────┐
│          RAG Engine (MODULAR)           │
│                                         │
│  query_engine/    混合检索               │
│  ├── dense_retriever    (语义向量)       │
│  ├── sparse_retriever   (BM25关键词)     │
│  ├── fusion.RRF        (融合排序)        │
│  └── reranker          (重排精排)        │
│                                         │
│  ingestion/    数据摄取管道              │
│  ├── chunking/         (分块)            │
│  ├── embedding/        (编码)            │
│  ├── transform/        (图像描述等)       │
│  └── storage/          (存储)            │
│                                         │
│  libs/       可插拔抽象层                │
│  ├── llm/             OpenAI/Azure/Ollama│
│  ├── embedding/       编码模型           │
│  ├── reranker/        重排序模型         │
│  └── vector_store/    Chroma/Qdrant      │
│                                         │
│  mcp_server/  MCP工具接口               │
│  └── tools/query_knowledge_hub           │
│                                         │
│  observability/ 管理面板 (Streamlit)     │
└─────────────────────────────────────────┘
```

### 技术栈

| 层 | 技术 |
|----|------|
| Agent范式 | ReAct / Plan-and-Solve / Reflection |
| RAG检索 | Dense向量 + BM25稀疏 + RRF融合 + Cross-Encoder重排 |
| 文档处理 | MarkItDown (PDF/Office/图片/音频→Markdown) |
| 存储 | Chroma/Qdrant + BM25索引 |
| 协议桥接 | MCP (Model Context Protocol, stdio传输) |
| 可观测性 | Streamlit管理面板 + 全链路追踪 |
| 评估 | Ragas + 自定义评估指标 |
| LLM后端 | OpenAI / DeepSeek / Ollama (可插拔) |

---

## 目录结构

```
agent-rag-mcp/
├── agent_engine/           # 智能编码助手引擎 (源自YYHDBL-HelloCodeAgentCli)
│   ├── agents/             # Agent范式实现
│   ├── core/               # LLM、消息、配置
│   ├── tools/              # 工具注册表和内置工具
│   │   ├── builtin/        # 文件读写、Shell、MCP、搜索等
│   │   └── ...
│   ├── memory/             # 记忆系统
│   └── ...
│
├── rag_engine/             # 模块化RAG引擎 (源自MODULAR-RAG-MCP-SERVER)
│   ├── src/
│   │   ├── core/           # 查询引擎、答案生成、链路追踪
│   │   ├── ingestion/      # 数据摄取管道
│   │   ├── libs/           # 可插拔抽象层
│   │   ├── mcp_server/     # MCP协议服务
│   │   └── observability/  # Streamlit面板
│   └── config/             # YAML配置文件
│
├── bridge/                 # 桥接层 (本项目核心贡献)
│   ├── mcp_client.py       # MCP客户端，连接rag_engine的MCP Server
│   ├── rag_tool_adapter.py # 将MCP工具包装成agent_engine可用的Tool
│   ├── fusion_agent.py     # 正式融合版Agent工厂
│   ├── agent_with_rag.py   # 预配置好的Agent+RAG集成入口
│   ├── web_chat.py         # Agent+RAG Web Chat 页面
│   └── start_web.py        # Web Chat 启动脚本
├── docs/
│   └── FUSION_ARCHITECTURE.md # 正式融合架构说明
│
├── examples/               # 使用示例
├── requirements.txt        # 总依赖
└── README.md               # 本文件
```

---

## 快速开始

### 1. 安装依赖

```bash
# 安装融合项目依赖
pip install -r requirements.txt

# 以可编辑模式安装 RAG 引擎，注册 src 包
pip install -e rag_engine
```

如果需要使用 `agent_engine/tools/builtin/protocol_tools.py` 中的额外协议工具，
再单独安装可选依赖：

```bash
pip install "hello-agents[all]==0.2.7"
```

### 2. 配置

编辑 `rag_engine/config/settings.yaml`，配置你的 LLM API Key：

```yaml
llm:
  provider: "deepseek"    # 或 openai, ollama
  model: "deepseek-chat"
  api_key: "YOUR_KEY"

embedding:
  provider: "dashscope"
  model: "text-embedding-v4"
  dimensions: 1024
  base_url: "https://dashscope.aliyuncs.com/compatible-mode/v1"
  api_key: ""  # 推荐使用环境变量 DASHSCOPE_API_KEY
```

PowerShell 中设置百炼 Embedding Key：

```powershell
$env:DASHSCOPE_API_KEY="你的阿里云百炼API Key"
```

### 3. 启动RAG引擎（MCP Server）

首次使用前，先摄取一批文档：

```bash
python rag_engine/ingest.py --path path/to/docs --collection default
```

```bash
# 终端1: 启动RAG MCP Server
cd rag_engine && python main.py
```

### 4. 运行Agent

```bash
# 终端2: 启动Agent（自动通过MCP连接RAG引擎）
cd agent_engine && python -m code_agent.hello_code_cli
```

或使用桥接层统一启动：

```bash
python bridge/agent_with_rag.py
```

如果只想运行 Agent，不自动启动 RAG：

```bash
python bridge/agent_with_rag.py --no-start-rag
```

### 5. 启动 Web 页面

本项目提供两个 Streamlit 页面：

```bash
# Agent + RAG 聊天页面
python bridge/start_web.py --port 8502

# RAG 管理与可观测面板
python rag_engine/start_dashboard.py --port 8501
```

Web Chat 支持两种模式：

- `Direct RAG`：直接调用 RAG 知识库检索，适合验证文档是否已成功入库。
- `Agent + RAG`：由 Agent 决定何时调用 RAG 工具，适合展示 Agent 工具调用链路。
- `LangGraph Agent`：使用 LangGraph 编排 Router / RAG Agent / General Agent / Verifier 多 Agent 协作，并用 LangChain Core 的 `StructuredTool` 包装 RAG 查询。

### 正式融合版约定

- 知识库检索统一使用 `rag_engine`。
- Agent 侧通过 `query_knowledge` / `list_knowledge_collections` 调用 RAG。
- `agent_engine/memory` 保留为原 Agent 项目的 legacy 模块，不作为正式 RAG 后端。
- 本地代码仓库证据使用 `terminal` / `context_fetch`，外部文档知识使用 `query_knowledge`。

### LangGraph / LangChain 集成

为了便于 Agent 实习项目展示，`bridge/langgraph_agent.py` 提供了一条可选 LangGraph 多 Agent 链路：

```text
用户问题
  -> Router Agent 判断是否需要知识库
  -> RAG Agent 或 General Agent
  -> Verifier Agent 检查答案质量和 grounding
  -> Final 节点输出最终回答
```

如果本地未安装 LangGraph：

```powershell
pip install langgraph langchain-core -i https://pypi.tuna.tsinghua.edu.cn/simple --trusted-host pypi.tuna.tsinghua.edu.cn
```

---

## 项目亮点

1. **Agent + RAG + MCP 三位一体**
   - Agent 负责推理决策和工具调度
   - RAG 负责知识检索和答案生成
   - MCP 负责二者之间的标准化通信

2. **全链路可插拔架构**
   - LLM / Embedding / Reranker / VectorStore 均可通过配置文件切换
   - 支持 OpenAI / Azure / DeepSeek / Ollama 等多种后端

3. **混合检索 + 重排**
   - Dense Embedding 语义匹配 + BM25 关键词精确匹配
   - RRF 融合后可选 Cross-Encoder 精排

4. **多种 Agent 范式**
   - 简单问答 → ReAct推理 → Plan-and-Solve规划 → Reflection反思
   - 可根据任务复杂度动态选择

5. **可观测性**
   - 全链路追踪：每次查询的中间状态都可见
   - Streamlit Dashboard：文档管理、索引管理、查询追踪
