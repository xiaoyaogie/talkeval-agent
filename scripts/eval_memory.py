"""跨会话长期记忆端到端验收脚本（抽取 -> 脏值清洗 -> 增量覆盖 -> 跨会话准确回忆）。"""

import sys
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.llm_client import chat
from src.memory import (
    build_memory_system_prompt,
    extract_and_save_memory,
    get_user_memory,
)


def run_memory_eval() -> None:
    """使用隔离临时 SQLite 库验证 3 轮跨会话长期记忆完整闭环。"""
    with tempfile.TemporaryDirectory() as tmp_dir:
        test_db = Path(tmp_dir) / "test_memory.db"
        user_id = "eval_user_001"

        print("========== 第 1 通对话：首次抽取并验证脏值过滤 ==========")
        msg_1 = "哥们我上个月失业了，手头实在紧，下月15号发工资一定先还3000块，另外别在下午给我打电话我在跑兼职。"
        saved_1 = extract_and_save_memory(user_id, msg_1, db_path=test_db)
        mem_1 = get_user_memory(user_id, db_path=test_db)
        print("本轮写入:", saved_1)
        print("库内记忆:", mem_1)
        clean_ok = "无" not in mem_1.values()
        print("脏值'无'过滤校验:", "PASS" if clean_ok else "FAIL")

        print("\n========== 第 2 通对话：增量覆盖更新（不丢旧槽位） ==========")
        msg_2 = "不好意思工资推迟了，改成20号还2000块吧。"
        saved_2 = extract_and_save_memory(user_id, msg_2, db_path=test_db)
        mem_2 = get_user_memory(user_id, db_path=test_db)
        print("本轮更新:", saved_2)
        print("库内最新记忆:", mem_2)
        keep_pref_ok = "contact_pref" in mem_2
        update_plan_ok = "2000" in mem_2.get("repay_plan", "")
        print("旧联系偏好保留校验:", "PASS" if keep_pref_ok else "FAIL")
        print("新还款计划覆盖校验:", "PASS" if update_plan_ok else "FAIL")

        print("\n========== 第 3 通对话（跨会话回访）：验证 AI 自动记住历史 ==========")
        base_prompt = "你是合规金融客服助手，回答简洁客观。"
        sys_prompt = build_memory_system_prompt(base_prompt, mem_2)
        msg_3 = "你好，我上次跟你们约好几号还多少钱来着？还有我哪个时间段不方便接电话？"

        res = chat(
            messages=[
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": msg_3},
            ],
            temperature=0.1,
        )
        reply = res["content"]
        print("用户提问:", msg_3)
        print("AI 回复:\n", reply)

        recall_ok = ("20" in reply) and ("2000" in reply) and ("下午" in reply)
        print("\n跨会话精准回忆校验:", "PASS" if recall_ok else "FAIL")


if __name__ == "__main__":
    run_memory_eval()
