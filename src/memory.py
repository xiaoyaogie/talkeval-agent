"""基于 SQLite 的跨会话长期记忆模块（结构化槽位抽取 + 脏值清洗 + UPSERT + 上下文注入）。"""

from datetime import datetime
from pathlib import Path
import sqlite3

from src.evaluator import parse_json_reply
from src.llm_client import chat
from src.retriever import should_retrieve

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "memory.db"

# 允许落库的 4 类标准业务槽位及其中文展示名
SLOT_LABELS = {
    "overdue_reason": "资金困难/逾期原因",
    "repay_plan": "承诺还款计划",
    "contact_pref": "联系时间偏好",
    "user_request": "用户核心诉求",
}

# 大模型未提取到信息时常输出的占位脏值，入库前统一过滤
EMPTY_VALUES = {"", "无", "暂无", "没有", "未提及", "未知", "none", "null", "n/a"}


def init_memory_db(db_path: Path = DEFAULT_DB_PATH) -> None:
    """初始化 SQLite 长期记忆表，通过联合唯一约束保证同槽位增量覆盖。"""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.execute("""
    CREATE TABLE IF NOT EXISTS user_memory (
        user_id TEXT NOT NULL,
        slot_type TEXT NOT NULL,
        slot_value TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        UNIQUE(user_id, slot_type)
    )
    """)
    conn.commit()
    conn.close()


def get_user_memory(user_id: str, db_path: Path = DEFAULT_DB_PATH) -> dict[str, str]:
    """按 user_id 查询该用户当前保存的全部历史记忆槽位。"""
    init_memory_db(db_path)
    conn = sqlite3.connect(db_path)
    rows = conn.execute(
        "SELECT slot_type, slot_value FROM user_memory WHERE user_id = ?",
        (user_id,),
    ).fetchall()
    conn.close()

    memories: dict[str, str] = {}
    for row in rows:
        memories[row[0]] = row[1]
    return memories


def save_user_memory(
    user_id: str,
    raw_slots: dict,
    db_path: Path = DEFAULT_DB_PATH,
) -> dict[str, str]:
    """清洗无效占位值后，将有效槽位 UPSERT 写入 SQLite，返回本次实际更新的槽位。"""
    init_memory_db(db_path)
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    saved: dict[str, str] = {}

    conn = sqlite3.connect(db_path)
    for slot_type in SLOT_LABELS:
        raw_val = raw_slots.get(slot_type)
        if raw_val is None:
            continue

        cleaned_val = str(raw_val).strip()
        if cleaned_val.lower() in EMPTY_VALUES:
            continue

        conn.execute(
            """
            INSERT INTO user_memory (user_id, slot_type, slot_value, updated_at)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(user_id, slot_type)
            DO UPDATE SET slot_value = excluded.slot_value, updated_at = excluded.updated_at
            """,
            (user_id, slot_type, cleaned_val, now_str),
        )
        saved[slot_type] = cleaned_val

    conn.commit()
    conn.close()
    return saved


def extract_and_save_memory(
    user_id: str,
    user_message: str,
    db_path: Path = DEFAULT_DB_PATH,
) -> dict[str, str]:
    """从单轮用户输入中抽取结构化业务槽位并持久化，容错失败不影响主对话。"""
    if not should_retrieve(user_message):
        return {}

    extract_prompt = f"""你是金融客服记忆抽取助手。请仅从下面用户原话中提取明确提到的信息，未提及的字段必须填 null，不要填“无”或自行猜测。
只返回纯 JSON，格式如下：
{{"overdue_reason": null, "repay_plan": null, "contact_pref": null, "user_request": null}}

字段说明：
- overdue_reason: 资金困难或逾期原因
- repay_plan: 明确提到的还款时间或金额计划
- contact_pref: 联系时间偏好或禁忌
- user_request: 用户提出的具体办理诉求

用户原话：{user_message}"""

    try:
        res = chat(messages=[{"role": "user", "content": extract_prompt}], temperature=0.0)
        raw_slots = parse_json_reply(res["content"])
        if not isinstance(raw_slots, dict):
            return {}
        return save_user_memory(user_id, raw_slots, db_path=db_path)
    except Exception:
        return {}


def build_memory_system_prompt(base_prompt: str, memories: dict[str, str]) -> str:
    """将用户历史记忆拼入 System Prompt，实现跨会话上下文感知。"""
    if not memories:
        return base_prompt

    lines = []
    for slot_type in SLOT_LABELS:
        if slot_type in memories:
            label = SLOT_LABELS[slot_type]
            lines.append(f"- {label}：{memories[slot_type]}")

    if not lines:
        return base_prompt

    memory_block = "\n".join(lines)
    return (
        f"{base_prompt}\n\n"
        "【该用户的历史对话记忆】\n"
        f"{memory_block}\n"
        "（当用户询问历史约定、还款计划或联系偏好时，请结合上述记忆准确回复，但仍需严格遵守合规要求。）"
    )
