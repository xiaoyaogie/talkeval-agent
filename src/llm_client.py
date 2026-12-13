"""OpenAI 兼容大模型调用客户端。"""

import os
import time
from dotenv import load_dotenv
from openai import OpenAI

# 模块加载时读取本地 .env 环境变量
load_dotenv()


def load_llm_config() -> dict:
    """读取并校验大模型接口基础配置。"""
    base_url = os.getenv("LLM_BASE_URL")
    api_key = os.getenv("LLM_API_KEY")
    model = os.getenv("LLM_MODEL")

    if not base_url or not api_key or not model:
        raise ValueError("缺少环境变量，请检查 .env 中的 LLM_BASE_URL / LLM_API_KEY / LLM_MODEL")

    return {
        "base_url": base_url,
        "api_key": api_key,
        "model": model,
    }


def chat(messages: list[dict], temperature: float = 0.2) -> dict:
    """发送对话请求，返回模型回复文本、使用模型及接口耗时（毫秒）。"""
    config = load_llm_config()
    client = OpenAI(base_url=config["base_url"], api_key=config["api_key"])

    start_ts = time.perf_counter()
    response = client.chat.completions.create(
        model=config["model"],
        messages=messages,
        temperature=temperature,
    )
    latency_ms = (time.perf_counter() - start_ts) * 1000
    content = (response.choices[0].message.content or "").strip()

    return {
        "content": content,
        "latency_ms": round(latency_ms, 1),
        "model": config["model"],
    }
