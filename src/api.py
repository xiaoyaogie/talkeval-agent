"""TalkEval Agent FastAPI 服务入口。"""

import json
from pathlib import Path

from fastapi import FastAPI

from src.evaluator import evaluate_reply
from src.llm_client import chat
from src.schemas import ChatRequest, ChatResponse, ComplianceResult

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
    description="面向金融与客服场景的可评测 AI 助手后端服务",
    version="0.2.0",
)


@app.get("/health")
def health_check() -> dict:
    """服务存活探针接口。"""
    return {"status": "ok", "version": "0.2.0"}


@app.post("/v1/chat", response_model=ChatResponse)
def chat_endpoint(req: ChatRequest) -> ChatResponse:
    """接收用户提问，调用大模型生成回复并执行实时两层合规校验。"""
    policy = load_compliance_policy()

    llm_res = chat(
        messages=[
            {"role": "system", "content": policy["system_prompt"]},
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
        compliance=ComplianceResult(**eval_res),
    )
