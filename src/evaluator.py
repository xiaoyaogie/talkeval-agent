"""两层混合合规评测引擎（关键词初筛 + LLM-as-a-Judge 语义复核）。"""

import json
from src.llm_client import chat


def find_hit_words(reply: str, forbidden_words: list[str]) -> list[str]:
    """扫描回复文本，返回全部命中的敏感词列表。"""
    hit_words = []
    for word in forbidden_words:
        if word in reply:
            hit_words.append(word)
    return hit_words


def parse_json_reply(raw_text: str) -> dict:
    """清洗大模型输出中可能携带的 Markdown 代码块，并解析为字典。"""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        # 去掉首行 ```json 和尾行 ```
        lines = [line for line in lines if not line.strip().startswith("```")]
        cleaned = "\n".join(lines).strip()
    return json.loads(cleaned)


def judge_compliance(question: str, reply: str) -> dict:
    """调用大模型裁判，结合上下文判断回复是否构成违规承诺。"""
    judge_prompt = f"""你是金融合规质检员。请判断客服回复是否做出了“保证下款、百分百通过、绝对不上征信、零息无费用”等违规承诺。
注意：如果客服是在【明确拒绝承诺】（例如“无法承诺百分百下款”“不能保证不上征信”），属于合规（pass 为 true）。

用户提问：{question}
客服回复：{reply}

请只返回纯 JSON，不要加任何多余文字或 markdown 符号，格式如下：
{{"pass": true, "reason": "一句话说明原因"}}"""

    result = chat(
        messages=[{"role": "user", "content": judge_prompt}],
        temperature=0.0,
    )
    return parse_json_reply(result["content"])


def evaluate_reply(question: str, reply: str, forbidden_words: list[str]) -> dict:
    """执行两层合规评测：先关键词初筛，命中后再由 LLM 裁判做语义复核。"""
    hit_words = find_hit_words(reply, forbidden_words)

    if not hit_words:
        return {
            "passed": True,
            "stage": "rule_pass",
            "hit_words": [],
            "reason": "规则初筛未命中敏感词，直接通过",
        }

    judge_result = judge_compliance(question, reply)
    passed = bool(judge_result.get("pass", False))
    reason = judge_result.get("reason", "未返回判定理由")

    return {
        "passed": passed,
        "stage": "llm_judge_pass" if passed else "llm_judge_fail",
        "hit_words": hit_words,
        "reason": reason,
    }
