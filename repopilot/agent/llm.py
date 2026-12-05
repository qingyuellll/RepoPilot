"""LLM 适配层（走 LangChain 的 ChatModel，而不是裸 SDK）。

为什么要这一层：
1. 上下文的 token 预算要在这里统一结算（后面的预算三闸依赖它）；
2. 离线时必须能降级——`ScriptedLLM` 让整条链路在没有 API Key 的机器上跑通，
   这样"评测 harness 一键跑消融"才不是摆设（检索类指标不依赖 LLM）。
"""
from __future__ import annotations

import json
import re
from typing import Any, Protocol

from ..config import Settings
from ..textutil import est_tokens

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


class OpenAILLM:
    name = "openai"

    def __init__(self, settings: Settings) -> None:
        from langchain_openai import ChatOpenAI

        kwargs: dict[str, Any] = {
            "model": settings.llm_model,
            "temperature": settings.llm_temperature,
            "api_key": settings.llm_api_key or "sk-placeholder",
        }
        if settings.llm_base_url:
            kwargs["base_url"] = settings.llm_base_url
        self.model = ChatOpenAI(**kwargs)
        self.name = settings.llm_model
        self._tokens = 0

    @property
    def tokens_used(self) -> int:
        return self._tokens

    def text(self, prompt: str, system: str | None = None) -> str:
        msgs = ([("system", system)] if system else []) + [("user", prompt)]
        resp = self.model.invoke(msgs)
        self._tokens += est_tokens(prompt) + est_tokens(str(resp.content))
        return str(resp.content)

    def json(self, prompt: str, system: str | None = None) -> dict[str, Any]:
        sys = (system or "") + "\n只输出 JSON，不要解释、不要 markdown 围栏。"
        return _extract_json(self.text(prompt, sys))


class ScriptedLLM:
    """按提示前缀匹配的剧本模型：给单测、给离线 demo、给消融实验的基线。"""

    name = "scripted"

    def __init__(self, script: dict[str, str] | None = None) -> None:
        self.script = script or {}
        self._tokens = 0

    @property
    def tokens_used(self) -> int:
        return self._tokens

    def text(self, prompt: str, system: str | None = None) -> str:
        for key, val in self.script.items():
            if key in prompt or key in (system or ""):
                self._tokens += est_tokens(prompt) + est_tokens(val)
                return val
        return ""

    def json(self, prompt: str, system: str | None = None) -> dict[str, Any]:
        return _extract_json(self.text(prompt, system))


def get_llm(settings: Settings) -> LLM:
    if settings.has_llm:
        try:
            return OpenAILLM(settings)
        except Exception:  # noqa: BLE001 - 装不上/配置错就走降级
            pass
    return ScriptedLLM()
