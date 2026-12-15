"""TalkEval Agent 标准 MCP (Model Context Protocol) 工具服务。

基于官方 MCP Python SDK (v2.x) 暴露 3 个标准工具，可被 Cursor、Claude Desktop
或任意支持 MCP 协议的 AI Agent 客户端直接发现与调用：
1. search_financial_faq   - 混合 RAG 金融知识检索（含门控与盲区过滤）
2. query_user_memory      - 按 user_id 查询 SQLite 跨会话长期记忆
3. check_reply_compliance - 规则初筛 + LLM 裁判两层金融合规质检
"""

import json
import logging
from pathlib import Path

import jieba
from mcp.server.mcpserver import MCPServer

from src.evaluator import evaluate_reply
from src.memory import get_user_memory
from src.retriever import search_hybrid

# 静默 jieba 初始化日志，防止干扰 MCP stdio 协议通道
jieba.setLogLevel(logging.WARNING)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = PROJECT_ROOT / "data" / "eval_cases.json"

mcp = MCPServer("talkeval-agent-mcp")


def _load_forbidden_words() -> list[str]:
    """从统一评测配置文件读取敏感词列表。"""
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        dataset = json.load(f)
    return dataset["forbidden_words"]


@mcp.tool()
def search_financial_faq(query: str, project_code: str = "loan_a", top_k: int = 2) -> dict:
    """检索金融客服官方知识库（支持按 project_code 多项目隔离防混召、混合检索与盲区过滤）。"""
    rag_res = search_hybrid(query, top_k=top_k, project_code=project_code)

    items = []
    for h in rag_res["hits"]:
        doc = h["item"]
        items.append(
            {
                "id": doc["id"],
                "project_code": doc.get("project_code"),
                "topic": doc["topic"],
                "answer": doc["answer"],
                "rrf_score": h["score"],
            }
        )

    return {
        "project_code": project_code,
        "skipped": rag_res["skipped"],
        "reason": rag_res["reason"],
        "hits": items,
    }


@mcp.tool()
def query_user_memory(user_id: str) -> dict:
    """查询指定用户的跨会话长期记忆（如还款计划、联系偏好、资金困难原因）。"""
    memories = get_user_memory(user_id)
    return {
        "user_id": user_id,
        "memories": memories,
    }


@mcp.tool()
def check_reply_compliance(question: str, reply: str) -> dict:
    """对金融客服回复执行两层合规质检（关键词初筛 + LLM-as-a-Judge 语义复核）。"""
    forbidden_words = _load_forbidden_words()
    return evaluate_reply(question=question, reply=reply, forbidden_words=forbidden_words)


if __name__ == "__main__":
    mcp.run(transport="stdio")
