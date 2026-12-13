# TalkEval Agent

面向金融与客服对话场景的**可评测 AI 助手后端与质量门禁框架**（持续演进中）。

## 核心特性规划

- [x] **v0.1 基础骨架**：OpenAI 兼容多模型接入与连通性自检
- [x] **v0.2 对话与自动化评测**：FastAPI 对话接口、Pydantic 契约校验、批量用例回放、规则+LLM裁判两层合规评测
- [ ] **v0.3 混合 RAG 与门控**：BM25 + 向量混合检索、检索路由门控与召回率基准对比
- [ ] **v0.4 长期记忆**：基于 SQLite 的跨会话结构化槽位抽取与上下文注入
- [ ] **v1.0 工具调用与交付**：MCP 标准工具集成、`pytest` 自动化测试与 Docker 一键部署

## 目录结构

```text
talkeval-agent/
├── src/
│   ├── llm_client.py   # OpenAI 兼容大模型客户端
│   ├── evaluator.py    # 规则初筛 + LLM-as-a-Judge 两层合规评测引擎
│   ├── schemas.py      # FastAPI 请求/响应 Pydantic 契约模型
│   └── api.py          # FastAPI 服务入口（/health, /v1/chat）
├── data/
│   └── eval_cases.json # 金融合规正向评测集与反向自检用例
├── scripts/
│   ├── health_check.py # 大模型接口连通性与延迟自检
│   └── run_eval.py     # 批量评测与反向拦截自检入口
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

# 4. 运行批量合规评测（含反向拦截自检）
python scripts/run_eval.py

# 5. 启动 FastAPI 对话与实时合规校验服务
uvicorn src.api:app --host 127.0.0.1 --port 8088 --reload
```

启动后可访问 Swagger 交互文档：`http://127.0.0.1:8088/docs`
