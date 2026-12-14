# TalkEval Agent

面向金融与客服对话场景的**可评测 AI 助手后端与质量门禁框架**（持续演进中）。

## 核心特性规划

- [x] **v0.1 基础骨架**：OpenAI 兼容多模型接入与连通性自检
- [x] **v0.2 对话与自动化评测**：FastAPI 对话接口、Pydantic 契约校验、批量用例回放、规则+LLM裁判两层合规评测
- [x] **v0.3 混合 RAG 与门控**：闲聊检索门控、BM25（含中文停用词过滤）+ 本地 BGE 语义向量、加权 RRF 融合、低分知识盲区兜底与召回率对比评测
- [x] **v0.4 长期记忆**：基于 SQLite 的跨会话结构化槽位抽取、占位脏值清洗、UPSERT 增量更新与上下文自动注入
- [ ] **v1.0 工具调用与交付**：MCP 标准工具集成、`pytest` 自动化测试与 Docker 一键部署

## 实测评测基准（当前版本）

### 1. 合规评测（`scripts/run_eval.py`）
- **正向金融边界用例**：6/6 通过（100%），LLM 裁判成功纠正纯规则产生的多次否定语境误报
- **反向真违规拦截校验**：2/2 成功拦截（100%）

### 2. RAG 召回对比（`scripts/eval_rag.py`，10 条口语/精准金融测试集）

| 检索策略 | Top-1 命中率 | Top-2 命中率 | 说明 |
| :--- | :---: | :---: | :--- |
| 纯 BM25 关键词 | 6/10 (60%) | 7/10 (70%) | 对零重合词的口语同义问法易漏召 |
| 纯 BGE 语义向量 (`bge-small-zh-v1.5`) | 10/10 (100%) | 10/10 (100%) | 语义理解强，需配合低分阈值防盲区误召 |
| **混合 RAG（加权 RRF + 门控 + 阈值兜底）** | **10/10 (100%)** | **10/10 (100%)** | 兼顾专词匹配与语义召回，闲聊跳过 3/3、盲区兜底 1/1 |

### 3. 跨会话长期记忆验收（`scripts/eval_memory.py`）
- 占位脏值过滤（`"无"`/`"null"` 不入库）、同槽位 UPSERT 增量覆盖、旧偏好保留及跨会话精准回忆全链路通过。

## 目录结构

```text
talkeval-agent/
├── src/
│   ├── llm_client.py   # OpenAI 兼容大模型客户端
│   ├── evaluator.py    # 规则初筛 + LLM-as-a-Judge 两层合规评测引擎
│   ├── retriever.py    # 混合 RAG 检索引擎（门控 + BM25 + BGE + 加权 RRF）
│   ├── memory.py       # SQLite 跨会话长期记忆（抽取 + 清洗 + UPSERT + 注入）
│   ├── schemas.py      # FastAPI 请求/响应 Pydantic 契约模型
│   └── api.py          # FastAPI 服务入口（/health, /v1/chat, /v1/memory/{user_id}）
├── data/
│   ├── eval_cases.json     # 金融合规正向与反向评测集
│   ├── faq_kb.json         # 金融客服官方 FAQ 知识库
│   └── rag_eval_cases.json # RAG 口语/精准召回对比评测集
├── scripts/
│   ├── health_check.py # 大模型接口连通性与延迟自检
│   ├── run_eval.py     # 合规批量评测与反向拦截自检
│   ├── eval_rag.py     # RAG 三策略召回对比与门控/盲区验收
│   └── eval_memory.py  # 跨会话长期记忆 3 轮端到端验收
├── .env.example        # 环境变量模板
└── requirements.txt    # Python 依赖声明
```

## 快速开始

```bash
# 1. 创建并激活虚拟环境
python3 -m venv .venv
source .venv/bin/activate

# 2. 安装依赖
pip install -r requirements.txt

# 3. 配置环境变量
cp .env.example .env

# 4. 运行三套自动化评测脚本
python scripts/run_eval.py
python scripts/eval_rag.py
python scripts/eval_memory.py

# 5. 启动 FastAPI 服务
uvicorn src.api:app --host 127.0.0.1 --port 8088 --reload
```

启动后可访问 Swagger 交互文档：`http://127.0.0.1:8088/docs`
