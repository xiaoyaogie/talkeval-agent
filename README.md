# TalkEval Agent

面向金融与客服对话场景的**可评测 AI 助手后端与质量门禁框架**（持续演进中）。

## 核心特性规划

- [x] **v0.1 基础骨架**：OpenAI 兼容多模型接入与连通性自检
- [ ] **v0.2 对话与自动化评测**：FastAPI 对话接口、批量用例回放、合规违禁词与意图断言报告
- [ ] **v0.3 混合 RAG 与门控**：BM25 + 向量混合检索、检索路由门控与召回率基准对比
- [ ] **v0.4 长期记忆**：基于 SQLite 的跨会话结构化槽位抽取与上下文注入
- [ ] **v1.0 工具调用与交付**：MCP 标准工具集成、`pytest` 自动化测试与 Docker 一键部署

## 目录结构

```text
talkeval-agent/
├── src/                # 核心业务源码
├── scripts/            # 运维自检与评测执行脚本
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

# 3. 配置环境变量并运行连通性自检
cp .env.example .env
python scripts/health_check.py
```
