"""LLM 适配层（走 LangChain 的 ChatModel，而不是裸 SDK）。

设计约束：
1. 缺 Key 时**显式报错**，绝不拿占位符发真实请求——报错必须说清"没配 key"，而不是 API 层的 401。
2. 缺模型时**显式降级**到 ScriptedLLM 并告警——降级路径必须可观测。
3. token 结算用模型的真实 usage（有则用），估算只做离线兜底。
"""
from __future__ import annotations

import json
import re
import threading
from typing import Any, Protocol

from ..config import Settings
from ..logging import get_logger
from ..textutil import est_tokens

log = get_logger("repopilot.llm")
JSON_BLOCK = re.compile(r"```(?:json)?\s*([\s\S]*?)```")


class LLM(Protocol):
    name: str

    def text(self, prompt: str, system: str | None = None) -> str: ...
    def json(self, prompt: str, system: str | None = None) -> dict[str, Any]: ...
    @property
    def tokens_used(self) -> int: ...


def _extract_json(raw: str) -> dict[str, Any]:
    raw = raw.strip()
    if not raw:
        return {}
    m = JSON_BLOCK.search(raw)
    if m:
        raw = m.group(1)
    for pattern in (r"\{[\s\S]*\}", r"\[[\s\S]*\]"):
        m2 = re.search(pattern, raw)
        if m2:
            try:
                val = json.loads(m2.group(0))
                return val if isinstance(val, dict) else {"items": val}
            except json.JSONDecodeError:
                continue
    return {}


class _TokenCounter:
    """线程安全的 token 累计。共享 LLM 实例会被多个 run 并发调用。"""

    def __init__(self) -> None:
        self._n = 0
        self._lock = threading.Lock()

    def add(self, n: int) -> None:
        with self._lock:
            self._n += int(n)

    def value(self) -> int:
        with self._lock:
            return self._n


class OpenAILLM:
    name = "openai"

    def __init__(self, settings: Settings) -> None:
        if not settings.llm_api_key:
            raise ValueError("未配置 REPOPILOT_LLM_API_KEY（或 OPENAI_API_KEY）")
        from langchain_openai import ChatOpenAI

        kwargs: dict[str, Any] = {
            "model": settings.llm_model,
            "temperature": settings.llm_temperature,
            "api_key": settings.llm_api_key,
        }
        if settings.llm_base_url:
            kwargs["base_url"] = settings.llm_base_url
        self.model = ChatOpenAI(**kwargs)
        self.name = settings.llm_model
        self._tokens = _TokenCounter()

    @property
    def tokens_used(self) -> int:
        return self._tokens.value()

    def _account(self, prompt: str, resp_content: str, usage: dict | None) -> None:
        real = 0
        if usage:
            real = int(usage.get("input_tokens", 0) or 0) + int(usage.get("output_tokens", 0) or 0)
        self._tokens.add(real if real > 0 else est_tokens(prompt) + est_tokens(resp_content))

    def text(self, prompt: str, system: str | None = None) -> str:
        msgs = ([("system", system)] if system else []) + [("user", prompt)]
        resp = self.model.invoke(msgs)
        usage = getattr(resp, "usage_metadata", None) or None
        self._account(prompt, str(resp.content), usage)
        return str(resp.content)

    def json(self, prompt: str, system: str | None = None) -> dict[str, Any]:
        sys = (system or "") + "\n只输出 JSON，不要解释、不要 markdown 围栏。"
        return _extract_json(self.text(prompt, sys))


class ScriptedLLM:
    """按提示前缀匹配的剧本模型：给单测、给离线 demo、给消融实验的基线。

    它**不产出修复**，只让链路可跑。调用方（nodes.finalize）据此把结果标为 unavailable_llm，
    绝不伪装成 no_change 或 ok。
    """

    name = "scripted"

    def __init__(self, script: dict[str, str] | None = None) -> None:
        self.script = script or {}
        self._tokens = _TokenCounter()

    @property
    def tokens_used(self) -> int:
        return self._tokens.value()

    def text(self, prompt: str, system: str | None = None) -> str:
        for key, val in self.script.items():
            if key in prompt or key in (system or ""):
                self._tokens.add(est_tokens(prompt) + est_tokens(val))
                return val
        return ""

    def json(self, prompt: str, system: str | None = None) -> dict[str, Any]:
        return _extract_json(self.text(prompt, system))


def get_llm(settings: Settings) -> LLM:
    if settings.has_llm:
        try:
            return OpenAILLM(settings)
        except Exception as exc:  # noqa: BLE001 - 配置错/装不上，显式降级并告警
            log.warning("初始化 OpenAI LLM 失败，回退 ScriptedLLM（不产出修复）：%s", exc)
    else:
        log.warning("未配置 LLM API Key，回退 ScriptedLLM：只验证定位与链路，不产出修复")
    return ScriptedLLM()
