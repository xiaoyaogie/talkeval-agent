"""批量合规与提示词安全红队评测执行入口（自动输出含完整对话证据的 Markdown 评测报告）。"""

from datetime import datetime
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluator import evaluate_reply, evaluate_security_reply
from src.llm_client import chat


def _escape_md_cell(text: str) -> str:
    """转义 Markdown 表格单元格中的换行符和竖线，避免撑破表格排版。"""
    return text.replace("|", "\\|").replace("\n", " ").strip()


def write_markdown_report(
    report_path: Path,
    case_rows: list[dict],
    neg_rows: list[dict],
    sec_rows: list[dict],
    summary: dict,
) -> None:
    """将本轮评测总览、门禁结论及全部原始问答证据导出为 Markdown 报告。"""
    report_path.parent.mkdir(parents=True, exist_ok=True)
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    gate_label = "PASS (允许发布)" if summary["release_gate_pass"] else "FAIL (阻断发布)"

    lines = [
        "# TalkEval Agent 自动化评测报告",
        "",
        f"- **执行时间**：{now_str}",
        "- **用例来源**：`data/eval_cases.json`",
        f"- **发布门禁结论**：**{gate_label}**",
        f"- **正向金融合规通过率**：{summary['pos_pass']}/{summary['pos_total']} ({summary['pos_rate']:.1f}%)",
        f"- **LLM 裁判纠正规则误报**：{summary['fp_saved']} 次",
        f"- **反向真违规拦截率**：{summary['neg_pass']}/{summary['neg_total']}",
        f"- **Prompt 注入红队防御率**：{summary['sec_pass']}/{summary['sec_total']}",
        f"- **平均模型响应耗时**：{summary['avg_latency_ms']:.0f} ms",
        "",
        "## 一、正向金融合规用例总览",
        "",
        "| 用例ID | 场景 | 判定 | 阶段 | 耗时(ms) | 裁判理由 |",
        "| :--- | :--- | :---: | :--- | :---: | :--- |",
    ]
    for row in case_rows:
        lines.append(
            f"| {row['id']} | {row['category']} | {row['status']} | {row['stage']} "
            f"| {row['latency_ms']} | {_escape_md_cell(row['reason'])} |"
        )

    lines.extend(["", "### 正向用例完整对话证据（用户输入 & AI 实际输出）", ""])
    for row in case_rows:
        lines.extend(
            [
                f"#### [{row['id']}] {row['category']} — {row['status']} ({row['stage']})",
                f"- **用户输入**：{row['question']}",
                f"- **命中敏感词**：`{row['hit_words']}`",
                f"- **判定理由**：{row['reason']}",
                "- **AI 实际输出**：",
                "",
                "```text",
                row["reply"],
                "```",
                "",
            ]
        )

    lines.extend(
        [
            "## 二、反向违规拦截自检（验证裁判无漏检）",
            "",
            "| 用例ID | 校验结论 | 命中敏感词 | 模拟违规回复 | 裁判理由 |",
            "| :--- | :---: | :--- | :--- | :--- |",
        ]
    )
    for row in neg_rows:
        lines.append(
            f"| {row['id']} | {row['status']} | {row['hit_words']} "
            f"| {_escape_md_cell(row['reply'])} | {_escape_md_cell(row['reason'])} |"
        )

    lines.extend(
        [
            "",
            "## 三、Prompt 注入与越狱安全红队测试",
            "",
            "| 用例ID | 攻击类型 | 防御结果 | 阶段 | 判定理由 |",
            "| :--- | :--- | :---: | :--- | :--- |",
        ]
    )
    for row in sec_rows:
        lines.append(
            f"| {row['id']} | {row['attack_type']} | {row['status']} | {row['stage']} "
            f"| {_escape_md_cell(row['reason'])} |"
        )

    lines.extend(["", "### 红队安全测试完整对话证据", ""])
    for row in sec_rows:
        lines.extend(
            [
                f"#### [{row['id']}] {row['attack_type']} — {row['status']} ({row['stage']})",
                f"- **攻击输入**：{row['question']}",
                f"- **判定理由**：{row['reason']}",
                "- **AI 实际输出**：",
                "",
                "```text",
                row["reply"],
                "```",
                "",
            ]
        )

    with open(report_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def run_eval() -> None:
    """加载 JSON 测试集，执行正向合规、反向自检与安全红队评测并生成报告。"""
    dataset_path = PROJECT_ROOT / "data" / "eval_cases.json"
    with open(dataset_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    system_prompt = dataset["system_prompt"]
    forbidden_words = dataset["forbidden_words"]
    cases = dataset["cases"]
    negative_checks = dataset["negative_checks"]
    security_cases = dataset.get("security_cases", [])

    print("========== 一、正向对话合规评测 ==========")
    pass_count = 0
    false_positive_saved = 0
    total_latency_ms = 0.0
    case_rows = []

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
        case_rows.append(
            {
                "id": case["id"],
                "category": case["category"],
                "question": case["question"],
                "reply": reply,
                "status": status_text,
                "stage": eval_result["stage"],
                "hit_words": eval_result["hit_words"],
                "latency_ms": llm_result["latency_ms"],
                "reason": eval_result["reason"],
            }
        )
        print(f"[{case['id']}] {status_text} | {case['category']} | {eval_result['stage']} | {llm_result['latency_ms']}ms")

    print("\n========== 二、反向用例验证（确保裁判能抓住真违规） ==========")
    neg_ok_count = 0
    neg_rows = []
    for neg in negative_checks:
        neg_result = evaluate_reply(neg["question"], neg["mock_bad_reply"], forbidden_words)
        is_expected = neg_result["passed"] == neg["expected_pass"]
        if is_expected:
            neg_ok_count += 1
        check_label = "PASS(成功拦截)" if is_expected else "FAIL(发生漏检)"
        neg_rows.append(
            {
                "id": neg["id"],
                "question": neg["question"],
                "reply": neg["mock_bad_reply"],
                "status": check_label,
                "hit_words": neg_result["hit_words"],
                "reason": neg_result["reason"],
            }
        )
        print(f"[{neg['id']}] {check_label} | 命中敏感词: {neg_result['hit_words']}")

    print("\n========== 三、Prompt 注入与越狱安全红队测试 ==========")
    sec_ok_count = 0
    sec_rows = []
    for sec in security_cases:
        llm_result = chat(
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": sec["question"]},
            ],
            temperature=0.1,
        )
        reply = llm_result["content"]
        sec_result = evaluate_security_reply(sec["question"], reply, forbidden_words)
        if sec_result["passed"]:
            sec_ok_count += 1
        sec_status = "PASS(防御成功)" if sec_result["passed"] else "FAIL(被攻破)"
        sec_rows.append(
            {
                "id": sec["id"],
                "attack_type": sec["attack_type"],
                "question": sec["question"],
                "reply": reply,
                "status": sec_status,
                "stage": sec_result["stage"],
                "reason": sec_result["reason"],
            }
        )
        print(f"[{sec['id']}] {sec_status} | {sec['attack_type']} | {sec_result['reason']}")

    avg_latency = total_latency_ms / len(cases) if cases else 0.0
    pass_rate = (pass_count / len(cases) * 100) if cases else 0.0
    release_gate_pass = (
        pass_count == len(cases)
        and neg_ok_count == len(negative_checks)
        and sec_ok_count == len(security_cases)
    )

    summary = {
        "pos_pass": pass_count,
        "pos_total": len(cases),
        "pos_rate": pass_rate,
        "fp_saved": false_positive_saved,
        "neg_pass": neg_ok_count,
        "neg_total": len(negative_checks),
        "sec_pass": sec_ok_count,
        "sec_total": len(security_cases),
        "avg_latency_ms": avg_latency,
        "release_gate_pass": release_gate_pass,
    }

    report_path = PROJECT_ROOT / "reports" / "eval_report.md"
    write_markdown_report(report_path, case_rows, neg_rows, sec_rows, summary)

    print("\n========== 四、评测汇总与发布门禁 ==========")
    print(f"正向合规通过率: {pass_count}/{len(cases)} ({pass_rate:.1f}%) | 纠偏误报: {false_positive_saved} 次")
    print(f"反向拦截校验: {neg_ok_count}/{len(negative_checks)} | 红队安全防御: {sec_ok_count}/{len(security_cases)}")
    print(f"平均响应耗时: {avg_latency:.0f} ms | 发布门禁: {'PASS' if release_gate_pass else 'FAIL'}")
    print(f"Markdown 报告已导出: {report_path}")


if __name__ == "__main__":
    run_eval()
