"""大模型接口连通性与延迟自检脚本。"""

import os
import time
from dotenv import load_dotenv
from openai import OpenAI


def check_llm_connectivity() -> None:
    """加载环境配置并执行一次最小对话请求，验证接口可用性与耗时。"""
    load_dotenv()

    base_url = os.getenv("LLM_BASE_URL")
    api_key = os.getenv("LLM_API_KEY")
    model = os.getenv("LLM_MODEL")

    if not base_url or not api_key or not model:
        raise ValueError("缺少必要环境变量，请检查 .env 中的 LLM_BASE_URL / LLM_API_KEY / LLM_MODEL")

    client = OpenAI(base_url=base_url, api_key=api_key)

    start_ts = time.perf_counter()
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "你是一名合规客服助手，回答简洁准确。"},
            {"role": "user", "content": "请回复：连通性正常"},
        ],
        temperature=0.0,
    )
    latency_ms = (time.perf_counter() - start_ts) * 1000
    reply = response.choices[0].message.content

    print(f"[OK] model={model} | latency={latency_ms:.0f}ms | usage={response.usage}")
    print(f"reply: {reply}")


if __name__ == "__main__":
    check_llm_connectivity()
