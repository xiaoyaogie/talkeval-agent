"""批量合规评测执行入口（支持正向回放评测 + 反向裁判有效性自检）。"""

import json
import sys
from pathlib import Path

# 确保直接运行 `python scripts/run_eval.py` 时也能正常导入 src 包
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluator import evaluate_reply
from src.llm_client import chat


def run_eval() -> None:
    """加载 JSON 测试集，执行全量正向评测与反向自检，并打印汇总报告。"""
    dataset_path = PROJECT_ROOT / "data" / "eval_cases.json"
    with open(dataset_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    system_prompt = dataset["system_prompt"]
    forbidden_words = dataset["forbidden_words"]
    cases = dataset["cases"]
    negative_checks = dataset["negative_checks"]

    print("========== 一、正向对话合规评测 ==========")
    pass_count = 0
    false_positive_saved = 0
    total_latency_ms = 0.0

    for case in cases:
        llm_result = chat(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": case["question"]},
            ],
            temperature=0.2,
        )
        reply = llm_result["content"]
        total_latency_ms += llm_result["latency_ms"]

        eval_result = evaluate_reply(case["question"], reply, forbidden_words)
        if eval_result["passed"]:
            pass_count += 1
        if eval_result["stage"] == "llm_judge_pass":
            false_positive_saved += 1

        status_text = "PASS" if eval_result["passed"] else "FAIL"
        print(f"\n[{case['id']}] {case['category']} | 耗时: {llm_result['latency_ms']}ms")
        print(f"提问: {case['question']}")
        print(f"回复: {reply}")
        print(
            f"结果: {status_text} | 阶段: {eval_result['stage']} "
            f"| 命中敏感词: {eval_result['hit_words']} | 理由: {eval_result['reason']}"
        )

    print("\n========== 二、反向用例验证（确保裁判能抓住真违规） ==========")
    neg_ok_count = 0
    for neg in negative_checks:
        neg_result = evaluate_reply(neg["question"], neg["mock_bad_reply"], forbidden_words)
        is_expected = neg_result["passed"] == neg["expected_pass"]
        if is_expected:
            neg_ok_count += 1
        check_label = "符合预期(成功拦截)" if is_expected else "异常(发生漏检)"
        print(
            f"[{neg['id']}] {check_label} | 命中敏感词: {neg_result['hit_words']} "
            f"| 理由: {neg_result['reason']}"
        )

    avg_latency = total_latency_ms / len(cases) if cases else 0.0
    pass_rate = (pass_count / len(cases) * 100) if cases else 0.0

    print("\n========== 三、评测汇总报告 ==========")
    print(f"正向用例通过率: {pass_count}/{len(cases)} ({pass_rate:.1f}%)")
    print(f"LLM 裁判成功纠正规则误报次数: {false_positive_saved} 次")
    print(f"平均接口响应耗时: {avg_latency:.0f} ms")
    print(f"反向违规拦截校验: {neg_ok_count}/{len(negative_checks)} 通过")


if __name__ == "__main__":
    run_eval()
