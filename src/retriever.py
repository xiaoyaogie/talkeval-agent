"""混合 RAG 检索引擎（闲聊门控 + BM25 关键词 + BGE 语义向量 + RRF 融合 + 低分盲区过滤）。"""

import json
from pathlib import Path

import jieba
import numpy as np
from fastembed import TextEmbedding
from rank_bm25 import BM25Okapi

PROJECT_ROOT = Path(__file__).resolve().parent.parent
KB_PATH = PROJECT_ROOT / "data" / "faq_kb.json"
EMBED_MODEL_NAME = "BAAI/bge-small-zh-v1.5"

# 纯寒暄/闲聊词集合：命中后直接跳过知识库检索，降低延迟与无效召回
CHITCHAT_WORDS = {
    "你好",
    "您好",
    "在吗",
    "哈喽",
    "hi",
    "hello",
    "谢谢",
    "感谢",
    "多谢",
    "好的",
    "好吧",
    "知道了",
    "明白",
    "再见",
    "拜拜",
    "嗯",
    "哦",
}

# 常见中文虚词与标点停用词：避免 BM25 被“的/了/吗/我”等无意义词误导
STOP_WORDS = {
    "的", "了", "吗", "啊", "呢", "吧", "呀", "我", "你", "您", "他", "她", "它",
    "们", "是", "在", "有", "就", "都", "要", "会", "能", "这", "那", "和", "与",
    "及", "或", "个", "一", "把", "被", "给", "到", "上", "下", "里", "什么", "怎么",
    "？", "！", "，", "。", "、", "：", "；", "“", "”", "（", "）", " ", "?", "!", ",", ".",
}


def _tokenize(text: str) -> list[str]:
    """中文分词并过滤标点与高频无意义停用词。"""
    tokens = []
    for word in jieba.lcut(text.lower()):
        w = word.strip()
        if w and w not in STOP_WORDS:
            tokens.append(w)
    return tokens


# 模块级缓存：服务运行期间只加载一次知识库和向量模型
_INDEX_CACHE: dict | None = None


def should_retrieve(query: str) -> bool:
    """检索门控：判断用户提问是否需要查询知识库。"""
    cleaned = query.strip().lower()
    for ch in [" ", "，", "。", "！", "？", "!", "?", ",", ".", "~", "～"]:
        cleaned = cleaned.replace(ch, "")

    if not cleaned:
        return False
    if cleaned in CHITCHAT_WORDS:
        return False
    return True


def _load_index() -> dict:
    """加载 FAQ 知识库并初始化 BM25 与 BGE 向量索引（带内存缓存）。"""
    global _INDEX_CACHE
    if _INDEX_CACHE is not None:
        return _INDEX_CACHE

    with open(KB_PATH, "r", encoding="utf-8") as f:
        kb_list = json.load(f)

    doc_texts = []
    tokenized_docs = []
    id_to_item = {}

    for item in kb_list:
        full_text = f"{item['topic']} {item['question']} {item['answer']}"
        doc_texts.append(full_text)
        tokenized_docs.append(_tokenize(full_text))
        id_to_item[item["id"]] = item

    bm25 = BM25Okapi(tokenized_docs)
    embed_model = TextEmbedding(model_name=EMBED_MODEL_NAME)
    doc_vectors = list(embed_model.embed(doc_texts))

    _INDEX_CACHE = {
        "kb_list": kb_list,
        "id_to_item": id_to_item,
        "bm25": bm25,
        "embed_model": embed_model,
        "doc_vectors": doc_vectors,
    }
    return _INDEX_CACHE


def search_bm25(query: str, top_k: int = 2, project_code: str | None = "loan_a") -> list[dict]:
    """纯 BM25 关键词检索，支持按 project_code 硬隔离防止跨项目混召。"""
    idx = _load_index()
    kb_list = idx["kb_list"]
    scores = idx["bm25"].get_scores(_tokenize(query))

    scored_items = []
    for i in range(len(kb_list)):
        if project_code and kb_list[i].get("project_code") != project_code:
            continue
        if scores[i] > 0:
            scored_items.append((float(scores[i]), kb_list[i]))

    scored_items.sort(key=lambda x: x[0], reverse=True)

    results = []
    for score, item in scored_items[:top_k]:
        results.append({"item": item, "score": round(score, 4)})
    return results


def search_vector(
    query: str,
    top_k: int = 2,
    min_score: float = 0.52,
    project_code: str | None = "loan_a",
) -> list[dict]:
    """纯 BGE 语义向量检索，支持 project_code 硬隔离与 min_score 低分盲区过滤。"""
    idx = _load_index()
    kb_list = idx["kb_list"]
    doc_vectors = idx["doc_vectors"]
    q_vec = list(idx["embed_model"].embed([query]))[0]

    scored_items = []
    for i in range(len(kb_list)):
        if project_code and kb_list[i].get("project_code") != project_code:
            continue
        score = float(np.dot(q_vec, doc_vectors[i]))
        if score >= min_score:
            scored_items.append((score, kb_list[i]))

    scored_items.sort(key=lambda x: x[0], reverse=True)

    results = []
    for score, item in scored_items[:top_k]:
        results.append({"item": item, "score": round(score, 4)})
    return results


def search_hybrid(
    query: str,
    top_k: int = 2,
    min_vec_score: float = 0.52,
    rrf_k: int = 60,
    bm25_weight: float = 0.35,
    vec_weight: float = 0.65,
    project_code: str | None = "loan_a",
) -> dict:
    """执行完整混合检索：闲聊门控 -> 按项目隔离的 BM25 + 语义向量 -> 加权 RRF 融合排序。"""
    if not should_retrieve(query):
        return {
            "skipped": True,
            "project_code": project_code,
            "reason": "闲聊门控命中，跳过知识库检索",
            "hits": [],
        }

    idx = _load_index()
    total_docs = len(idx["kb_list"])

    # 先按 project_code 硬隔离拉取两路候选榜单，严防跨项目混召
    bm25_hits = search_bm25(query, top_k=total_docs, project_code=project_code)
    vec_hits = search_vector(query, top_k=total_docs, min_score=min_vec_score, project_code=project_code)

    # 若语义向量最高分都未达到及格线，说明属于知识盲区，直接兜底返回空
    if not vec_hits:
        return {
            "skipped": False,
            "project_code": project_code,
            "reason": f"未达到语义相似度阈值({min_vec_score})，判定为知识盲区",
            "hits": [],
        }

    # 白开水版加权 RRF 总分记分牌：按两路排名分别加权累加 1 / (rrf_k + rank)
    total_scores: dict[str, float] = {}

    for i in range(len(bm25_hits)):
        doc_id = bm25_hits[i]["item"]["id"]
        rank = i + 1
        if doc_id not in total_scores:
            total_scores[doc_id] = 0.0
        total_scores[doc_id] = total_scores[doc_id] + bm25_weight / (rrf_k + rank)

    for i in range(len(vec_hits)):
        doc_id = vec_hits[i]["item"]["id"]
        rank = i + 1
        if doc_id not in total_scores:
            total_scores[doc_id] = 0.0
        total_scores[doc_id] = total_scores[doc_id] + vec_weight / (rrf_k + rank)

    # 将记分牌整理为 (总分, doc_id) 列表并按总分降序排列
    ranked = []
    for doc_id in total_scores:
        ranked.append((total_scores[doc_id], doc_id))
    ranked.sort(key=lambda x: x[0], reverse=True)

    hits = []
    for score, doc_id in ranked[:top_k]:
        hits.append({"item": idx["id_to_item"][doc_id], "score": round(score, 5)})

    return {
        "skipped": False,
        "project_code": project_code,
        "reason": f"项目[{project_code}]混合 RRF 检索命中 {len(hits)} 条知识",
        "hits": hits,
    }


def build_rag_system_prompt(base_prompt: str, rag_result: dict) -> str:
    """根据检索结果拼装带参考知识的 System Prompt。"""
    if rag_result["skipped"]:
        return base_prompt

    hits = rag_result["hits"]
    if not hits:
        return (
            f"{base_prompt}\n\n"
            "【参考知识】\n"
            "（当前知识库未检索到与该问题直接相关的官方规则。请如实告知用户暂未查到相关政策，"
            "严禁编造客服电话或业务规则，并建议用户联系官方人工客服核实。）"
        )

    lines = []
    for h in hits:
        item = h["item"]
        lines.append(f"[{item['id']}] {item['topic']}：{item['answer']}")
    context = "\n".join(lines)

    return (
        f"{base_prompt}\n\n"
        "请严格依据以下【参考知识】回答用户问题，严禁编造知识中未提及的电话号码、费率或承诺：\n"
        f"【参考知识】\n{context}"
    )
