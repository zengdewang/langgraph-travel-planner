"""
utils/llm.py —— LLM 实例统一封装

职责：
- 从 .env 读取 DeepSeek API 配置（OpenAI 兼容协议）
- 提供 get_llm() 获取 ChatOpenAI 单例
- 支持同步 / 异步调用，结构化输出
"""

from __future__ import annotations

import os
from typing import Any

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI

# 从项目根目录加载 .env（适配从 trip_planner/ 子目录运行）
load_dotenv()

# ---- 单例 ----
_llm: ChatOpenAI | None = None


def get_llm() -> ChatOpenAI:
    """
    获取 DeepSeek ChatOpenAI 实例（OpenAI 兼容）。

    配置来源：.env 中的 OPENAI_API_KEY / OPENAI_BASE_URL / OPENAI_MODEL
    """
    global _llm
    if _llm is not None:
        return _llm

    api_key = os.getenv("OPENAI_API_KEY", "")
    base_url = os.getenv("OPENAI_BASE_URL", "https://api.deepseek.com")
    model = os.getenv("OPENAI_MODEL", "deepseek-chat")

    if not api_key:
        raise ValueError(
            "OPENAI_API_KEY 未设置！请在 .env 中配置 DeepSeek API Key:\n"
            "OPENAI_API_KEY=sk-xxx\n"
            "OPENAI_BASE_URL=https://api.deepseek.com\n"
            "OPENAI_MODEL=deepseek-chat"
        )

    _llm = ChatOpenAI(
        model=model,
        api_key=api_key,
        base_url=base_url,
        temperature=0.3,
        timeout=90,
        max_retries=2,
    )
    return _llm


def is_llm_available() -> bool:
    """检查 LLM 是否可用"""
    return bool(os.getenv("OPENAI_API_KEY", ""))


__all__ = ["get_llm", "is_llm_available"]
