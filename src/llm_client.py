"""LLM client wrapper — DeepSeek (OpenAI-compatible), OpenAI, DashScope.

Usage:
    client = build_llm_client(config)
    answer = client.chat([{"role": "user", "content": "..."}])
    json_result = client.chat_json([...])   # structured JSON output
"""

from __future__ import annotations

import json
import os
import logging
from abc import ABC, abstractmethod
from typing import List, Dict, Optional

logger = logging.getLogger(__name__)


class LLMClient(ABC):
    @abstractmethod
    def chat(self, messages: List[Dict[str, str]], **kwargs) -> str:
        ...

    def chat_json(self, messages: List[Dict[str, str]], **kwargs) -> dict:
        """Send messages and return parsed JSON response."""
        kwargs.setdefault("temperature", 0.0)
        raw = self.chat(messages, **kwargs)
        # Strip markdown code fences if present
        raw = raw.strip()
        if raw.startswith("```"):
            raw = raw.split("\n", 1)[-1]
            if raw.endswith("```"):
                raw = raw[:-3]
            raw = raw.strip()
        return json.loads(raw)


# ---------------------------------------------------------------------------
# DeepSeek (OpenAI-compatible)
# ---------------------------------------------------------------------------

class DeepSeekClient(LLMClient):
    def __init__(self, model: str = "deepseek-chat", api_key: str = "",
                 base_url: str = "https://api.deepseek.com"):
        from openai import OpenAI
        self.model = model
        self._client = OpenAI(api_key=api_key, base_url=base_url)

    def chat(self, messages: List[Dict[str, str]], **kwargs) -> str:
        resp = self._client.chat.completions.create(
            model=self.model,
            messages=messages,
            **kwargs,
        )
        return resp.choices[0].message.content or ""


# ---------------------------------------------------------------------------
# OpenAI
# ---------------------------------------------------------------------------

class OpenAIClient(LLMClient):
    def __init__(self, model: str = "gpt-4o-mini", api_key: str = ""):
        from openai import OpenAI
        self.model = model
        self._client = OpenAI(api_key=api_key)

    def chat(self, messages: List[Dict[str, str]], **kwargs) -> str:
        resp = self._client.chat.completions.create(
            model=self.model,
            messages=messages,
            **kwargs,
        )
        return resp.choices[0].message.content or ""


# ---------------------------------------------------------------------------
# DashScope
# ---------------------------------------------------------------------------

class DashScopeClient(LLMClient):
    def __init__(self, model: str = "qwen-plus", api_key: str = ""):
        import dashscope
        dashscope.api_key = api_key
        self.model = model

    def chat(self, messages: List[Dict[str, str]], **kwargs) -> str:
        import dashscope
        resp = dashscope.Generation.call(
            model=self.model,
            messages=messages,
            result_format="message",
            **kwargs,
        )
        if resp.status_code != 200:
            raise RuntimeError(f"DashScope error: {resp.code} {resp.message}")
        return resp.output.choices[0].message.content or ""


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def build_llm_client(config: dict) -> LLMClient:
    llm_cfg = config.get("llm", {})
    provider = llm_cfg.get("provider", "deepseek")
    model = llm_cfg.get("model", "deepseek-chat")

    # API key: explicit value or env var name
    api_key = llm_cfg.get("api_key", "")
    if not api_key:
        env_name = llm_cfg.get("api_key_env", "DEEPSEEK_API_KEY")
        api_key = os.environ.get(env_name, "")

    if not api_key:
        logger.warning("No API key found for LLM provider '%s'", provider)

    if provider == "deepseek":
        base_url = llm_cfg.get("base_url", "https://api.deepseek.com")
        return DeepSeekClient(model=model, api_key=api_key, base_url=base_url)
    elif provider == "openai":
        return OpenAIClient(model=model, api_key=api_key)
    elif provider == "dashscope":
        return DashScopeClient(model=model, api_key=api_key)
    else:
        raise ValueError(f"Unknown LLM provider: {provider}")
