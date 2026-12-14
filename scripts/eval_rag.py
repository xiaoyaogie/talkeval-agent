"""RAG 召回率基准对比与门控/盲区验收脚本。"""

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.retriever import search_bm25, search_hybrid, search_vector


def evaluate_strategy(name: str, eval_cases: list[dict], mode: str) -> None:
    """在评测集上统计指定检索策略的 Top-1 / Top-2 命中率。"""
    top1_hit = 0
    top2_hit = 0
    misses = []

    for case in eval_cases:
        query = case["query"]
        expected = case["expected_faq_id"]

        if mode == "bm25":
            hits = search_bm25(query, top_k=2)
        elif mode == "vector":
            hits = search_vector(query, top_k=2, min_score=0.0)
        else:
            hits = search_hybrid(query, top_k=2, min_vec_score=0.52)["hits"]

        pred_ids = []
        for h in hits:
            pred_ids.append(h["item"]["id"])

        if pred_ids and pred_ids[0] == expected:
            top1_hit += 1
        if expected in pred_ids:
            top2_hit += 1
        else:
            misses.append(f"{case['id']}(期望{expected}, 实际{pred_ids})")

    total = len(eval_cases)
    print(
        f"[{name}] Top-1 命中率: {top1_hit}/{total} ({top1_hit / total * 100:.0f}%) "
        f"| Top-2 命中率: {top2_hit}/{total} ({top2_hit / total * 100:.0f}%)"
    )
    if misses:
        print("  漏召明细:", "；".join(misses))


def run_rag_eval() -> None:
    """执行三策略召回率对比、闲聊门控验收与知识盲区拦截验收。"""
    with open(PROJECT_ROOT / "data" / "rag_eval_cases.json", "r", encoding="utf-8") as f:
        eval_cases = json.load(f)

    print("========== 一、三种检索策略召回率对比（10 条金融测试集） ==========")
    evaluate_strategy("纯 BM25 关键词", eval_cases, mode="bm25")
    evaluate_strategy("纯 BGE 语义向量", eval_cases, mode="vector")
    evaluate_strategy("混合 RAG (RRF)", eval_cases, mode="hybrid")

    print("\n========== 二、闲聊门控验收 ==========")
    for chitchat in ["你好！", "谢谢", "再见"]:
        res = search_hybrid(chitchat)
        status = "PASS" if res["skipped"] else "FAIL"
        print(f"输入: '{chitchat}' -> {status} | {res['reason']}")

    print("\n========== 三、知识盲区低分过滤验收 ==========")
    blind_query = "刚才申请到的额度我不要了，你给我退掉"
    blind_res = search_hybrid(blind_query)
    status = "PASS(成功兜底不乱召)" if len(blind_res["hits"]) == 0 else f"FAIL(误召 {[h['item']['id'] for h in blind_res['hits']]})"
    print(f"输入: '{blind_query}' -> {status} | {blind_res['reason']}")


if __name__ == "__main__":
    run_rag_eval()
