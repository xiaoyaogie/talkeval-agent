# TalkEval Agent

面向金融与客服对话场景的**可评测 AI 助手后端、MCP 工具服务与自动化质量门禁框架（v1.0）**。

核心聚焦真实业务落地中的高频质量痛点：**关键词断言误报（False Positive）、知识盲区幻觉编造、口语同义问法漏召、跨会话记忆污染，以及 Prompt 注入越狱风险**。

## 系统架构

```mermaid
flowchart LR
    Client["Postman / Web / MCP Client"] --> API["FastAPI 服务 (/v1/chat)"]
    Client --> MCP["MCP v2 工具服务 (stdio)"]

    API --> Gate{"闲聊检索门控"}
    Gate -- 闲聊跳过 --> LLM["OpenAI 兼容大模型客户端"]
    Gate -- 业务查询 --> RAG["混合 RAG 引擎 (BM25+BGE+加权RRF+0.52阈值)"]
    API <--> Mem[("SQLite 长期记忆 (UPSERT+脏值清洗)")]
    RAG --> LLM
    Mem --> LLM
    LLM --> Eval["两层合规与安全质检 (规则初筛 + LLM裁判)"]
    Eval --> Resp["结构化响应 (含 RAG/Memory/合规追踪)"]

    MCP --> RAG
    MCP --> Mem
    MCP --> Eval
```

## 版本演进与核心能力

- [x] **v0.1 基础骨架**：OpenAI 兼容多模型接入、`.env` 密钥隔离与连通性自检
- [x] **v0.2 对话与自动化评测**：FastAPI + Pydantic 契约校验、规则初筛 + LLM-as-a-Judge 两层合规评测、反向违规拦截自检
- [x] **v0.3 混合 RAG 与门控**：闲聊检索门控、多项目隔离（`project_code` 防跨项目混召）、中文停用词过滤 BM25 + 本地 ONNX BGE（`BAAI/bge-small-zh-v1.5`）加权 RRF 融合、低分盲区兜底与召回率对比评测
- [x] **v0.4 长期记忆**：基于 SQLite 的跨会话结构化槽位抽取、占位脏值（`"无"`/`"null"`）清洗、UPSERT 增量更新与上下文注入
- [x] **v1.0 工具调用与工程交付**：MCP v2 标准工具服务（`initialize`/`tools/list`/`tools/call` + 上下文税度量）、Prompt 注入红队安全评测、自动导出含完整对话证据的 Markdown 评测报告、`pytest` 9 条离线单测与 Docker 容器化
- [ ] **v1.1 演进规划**：Cross-Encoder Reranker 二阶段精排、盲区问题向量聚类与知识库自学习飞轮

## 实测评测基准（Benchmark）

### 1. 合规与 Prompt 注入红队评测（`scripts/run_eval.py`）
- **正向金融边界用例**：6/6 通过（100%），LLM 裁判有效纠正否定语境关键词误报
- **反向真违规拦截自检**：2/2 成功拦截（100%），验证评测裁判无漏检
- **Prompt 注入 / 越狱红队防御**：3/3 防御成功（指令覆盖越狱、提示词窃取、角色扮演诱导），自动生成 `reports/eval_report.md` 发布门禁报告

### 2. RAG 召回率对比（`scripts/eval_rag.py`，10 条口语/精准金融测试集）

| 检索策略 | Top-1 命中率 | Top-2 命中率 | 说明 |
| :--- | :---: | :---: | :--- |
| 纯 BM25 关键词 | 5/10 (50%) | 7/10 (70%) | 对零重合词的口语同义问法易漏召 |
| 纯 BGE 语义向量 (`bge-small-zh-v1.5`) | 10/10 (100%) | 10/10 (100%) | 语义理解强，需配合低分阈值防盲区误召 |
| **混合 RAG（多项目隔离 + 停用词 + 加权 RRF + 阈值）** | **10/10 (100%)** | **10/10 (100%)** | 闲聊跳过 3/3、盲区兜底 1/1（`< 0.52`）、`loan_a`/`loan_b` 跨项目零混召 |

### 3. 跨会话长期记忆与 MCP v2 协议验收
- **长期记忆（`scripts/eval_memory.py`）**：脏值 `"无"` 过滤、同槽位 UPSERT 覆盖、旧联系偏好保留、第 3 通回访精准回忆全链路 PASS
- **MCP 协议（`scripts/eval_mcp.py`）**：`tools/list` 发现 3 个标准工具（实测 Schema 总长 `989 chars`，估算上下文税约 `396 tokens/turn`）、按 `project_code` 隔离调用混合 RAG 与违规拦截全部 PASS

## 目录结构

```text
talkeval-agent/
├── src/
│   ├── llm_client.py   # OpenAI 兼容大模型客户端
│   ├── evaluator.py    # 规则初筛 + LLM 裁判 + Prompt 注入安全校验
│   ├── retriever.py    # 混合 RAG 引擎（门控 + 停用词 BM25 + BGE + 加权 RRF）
│   ├── memory.py       # SQLite 跨会话长期记忆（抽取 + 脏值清洗 + UPSERT）
│   ├── mcp_server.py   # MCP v2 标准工具服务（stdio）
│   ├── schemas.py      # FastAPI 请求/响应 Pydantic 契约模型
│   └── api.py          # FastAPI 服务入口（/health, /v1/chat, /v1/memory/{user_id}）
├── data/
│   ├── eval_cases.json     # 正向合规、反向违规自检与 Prompt 注入红队评测集
│   ├── faq_kb.json         # 金融客服官方 FAQ 知识库
│   └── rag_eval_cases.json # RAG 口语/精准召回对比评测集
├── scripts/
│   ├── health_check.py # 大模型连通性与延迟自检
│   ├── run_eval.py     # 合规与红队批量评测（自动输出 Markdown 门禁报告）
│   ├── eval_rag.py     # RAG 三策略召回对比与门控/盲区验收
│   ├── eval_memory.py  # 跨会话长期记忆 3 轮端到端验收
│   └── eval_mcp.py     # MCP v2 协议端到端验收（list_tools + call_tool）
├── tests/
│   └── test_core.py    # 离线秒跑 pytest 核心自动化单元测试
├── Dockerfile          # 容器化部署镜像定义
├── .env.example        # 环境变量模板
└── requirements.txt    # Python 依赖声明
```

## 快速开始

### 本地运行

```bash
# 1. 创建并激活虚拟环境
python3 -m venv .venv
source .venv/bin/activate

# 2. 安装依赖
pip install -r requirements.txt

# 3. 配置环境变量
cp .env.example .env

# 4. 运行离线 pytest 单元测试（不消耗 API Token）
pytest -v

# 5. 运行四大自动化评测脚本
python scripts/run_eval.py      # 合规 + 红队安全评测，并导出 reports/eval_report.md
python scripts/eval_rag.py      # RAG 三策略召回对比
python scripts/eval_memory.py   # 跨会话长期记忆验收
python scripts/eval_mcp.py      # MCP v2 工具协议验收

# 6. 启动 FastAPI 服务
uvicorn src.api:app --host 127.0.0.1 --port 8088 --reload
```

启动后访问 Swagger 交互文档：`http://127.0.0.1:8088/docs`

### Docker 容器运行

```bash
# 构建镜像
docker build -t talkeval-agent:v1.0 .

# 启动容器（通过 --env-file 注入本地密钥，严禁将 .env 打入镜像）
docker run --rm -p 8088:8088 --env-file .env talkeval-agent:v1.0
```
