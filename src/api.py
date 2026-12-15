"""TalkEval Agent FastAPI 服务入口。"""

import json
from pathlib import Path

from fastapi import FastAPI

from src.evaluator import evaluate_reply
from src.llm_client import chat
from src.memory import (
    build_memory_system_prompt,
    extract_and_save_memory,
    get_user_memory,
)
from src.retriever import build_rag_system_prompt, search_hybrid
from src.schemas import (
    ChatRequest,
    ChatResponse,
    ComplianceResult,
    MemoryTrace,
    RagTrace,
)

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
    description="面向金融与客服场景的可评测 AI 助手后端服务（混合 RAG + 长期记忆 + 实时合规质检）",
    version="1.0.0",
)


@app.get("/health")
def health_check() -> dict:
    """服务存活探针接口。"""
    return {"status": "ok", "version": "1.0.0"}


@app.get("/v1/memory/{user_id}")
def read_user_memory(user_id: str) -> dict:
    """查询指定用户当前保存的长期记忆槽位。"""
    return {
        "user_id": user_id,
        "memories": get_user_memory(user_id),
    }


@app.post("/v1/chat", response_model=ChatResponse)
def chat_endpoint(req: ChatRequest) -> ChatResponse:
    """接收用户提问，依次执行长期记忆加载、混合 RAG 检索、回复生成、记忆更新与实时合规校验。"""
    policy = load_compliance_policy()
    system_prompt = policy["system_prompt"]

    # 1. 若传入 user_id，先加载该用户的历史长期记忆并注入 System Prompt
    loaded_memory: dict[str, str] = {}
    if req.user_id:
        loaded_memory = get_user_memory(req.user_id)
        system_prompt = build_memory_system_prompt(system_prompt, loaded_memory)

    # 2. 执行按项目隔离的混合 RAG 检索并拼接参考知识
    if req.use_rag:
        rag_result = search_hybrid(req.question, top_k=2, project_code=req.project_code)
        system_prompt = build_rag_system_prompt(system_prompt, rag_result)

        hit_ids = []
        hit_topics = []
        for h in rag_result["hits"]:
            hit_ids.append(h["item"]["id"])
            hit_topics.append(h["item"]["topic"])

        rag_trace = RagTrace(
            enabled=True,
            project_code=req.project_code,
            skipped=rag_result["skipped"],
            reason=rag_result["reason"],
            hit_ids=hit_ids,
            hit_topics=hit_topics,
        )
    else:
        rag_trace = RagTrace(
            enabled=False,
            project_code=req.project_code,
            skipped=True,
            reason="请求参数关闭了 RAG",
            hit_ids=[],
            hit_topics=[],
        )

    # 3. 调用大模型生成回复
    llm_res = chat(
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": req.question},
        ],
        temperature=req.temperature,
    )

    # 4. 若启用了长期记忆，从本轮用户话术中增量抽取并更新槽位
    updated_memory: dict[str, str] = {}
    if req.user_id:
        updated_memory = extract_and_save_memory(req.user_id, req.question)

    memory_trace = MemoryTrace(
        enabled=bool(req.user_id),
        loaded=loaded_memory,
        updated=updated_memory,
    )

    # 5. 执行两层实时合规校验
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
        memory=memory_trace,
        compliance=ComplianceResult(**eval_res),
    )
