"""TalkEval Agent FastAPI 服务入口。"""

import json
from pathlib import Path

from fastapi import FastAPI

from src.evaluator import evaluate_reply
from src.llm_client import chat
from src.retriever import build_rag_system_prompt, search_hybrid
from src.schemas import ChatRequest, ChatResponse, ComplianceResult, RagTrace

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = PROJECT_ROOT / "data" / "eval_cases.json"


def load_compliance_policy() -> dict:
    """从统一评测配置加载系统提示词与敏感词清单，避免多处硬编码。"""
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        dataset = json.load(f)
    return {
        "system_prompt": dataset["system_prompt"],
        "forbidden_words": dataset["forbidden_words"],
    }


app = FastAPI(
    title="TalkEval Agent API",
    description="面向金融与客服场景的可评测 AI 助手后端服务（混合 RAG + 实时合规质检）",
    version="0.3.0",
)


@app.get("/health")
def health_check() -> dict:
    """服务存活探针接口。"""
    return {"status": "ok", "version": "0.3.0"}


@app.post("/v1/chat", response_model=ChatResponse)
def chat_endpoint(req: ChatRequest) -> ChatResponse:
    """接收用户提问，执行混合 RAG 检索、大模型回复生成与实时两层合规校验。"""
    policy = load_compliance_policy()
    system_prompt = policy["system_prompt"]

    if req.use_rag:
        rag_result = search_hybrid(req.question, top_k=2)
        system_prompt = build_rag_system_prompt(system_prompt, rag_result)

        hit_ids = []
        hit_topics = []
        for h in rag_result["hits"]:
            hit_ids.append(h["item"]["id"])
            hit_topics.append(h["item"]["topic"])

        rag_trace = RagTrace(
            enabled=True,
            skipped=rag_result["skipped"],
            reason=rag_result["reason"],
            hit_ids=hit_ids,
            hit_topics=hit_topics,
        )
    else:
        rag_trace = RagTrace(
            enabled=False,
            skipped=True,
            reason="请求参数关闭了 RAG",
            hit_ids=[],
            hit_topics=[],
        )

    llm_res = chat(
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": req.question},
        ],
        temperature=req.temperature,
    )

    eval_res = evaluate_reply(
        question=req.question,
        reply=llm_res["content"],
        forbidden_words=policy["forbidden_words"],
    )

    return ChatResponse(
        question=req.question,
        reply=llm_res["content"],
        latency_ms=llm_res["latency_ms"],
        model=llm_res["model"],
        rag=rag_trace,
        compliance=ComplianceResult(**eval_res),
    )
