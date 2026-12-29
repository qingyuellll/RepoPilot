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
from ..textutil import est_tokens, normalize_patch

log = get_logger("repopilot.llm")
JSON_BLOCK = re.compile(r"```(?:json)?\s*([\s\S]*?)```")
DIFF_BLOCK = re.compile(r"```(?:diff|patch)\s*([\s\S]*?)```")


class LLM(Protocol):
    name: str
    produces_patches: bool

    def text(self, prompt: str, system: str | None = None) -> str: ...
    def json(self, prompt: str, system: str | None = None) -> dict[str, Any]: ...
    @property
    def tokens_used(self) -> int: ...
    @property
    def last_tokens(self) -> int: ...
    def consume_last_tokens(self) -> int: ...


def _looks_like_diff(text: str) -> bool:
    return text.lstrip().startswith("---") and "@@" in text and "+++ " in text


def _extract_json(raw: str) -> dict[str, Any]:
    """从模型输出里取第一个完整 JSON 对象。

    旧实现用贪婪正则 `\\{[\\s\\S]*\\}`：响应里有两个对象时整体非法，直接返回空 dict；
    模型直接回 unified diff 时也变成空 dict，act 于是看不到补丁。
    这里用 raw_decode 在第一个 `{`/`[` 处解析，解析失败继续找下一个起点；
    纯 diff 响应转换成 {"patch": ...}。
    """
    raw = raw.strip()
    if not raw:
        return {}
    diff_block = DIFF_BLOCK.search(raw)
    if diff_block and _looks_like_diff(diff_block.group(1)):
        return {"patch": normalize_patch(diff_block.group(1))}
    if _looks_like_diff(raw):
        return {"patch": normalize_patch(raw)}
    m = JSON_BLOCK.search(raw)
    if m:
        raw = m.group(1).strip()
    decoder = json.JSONDecoder()
    for idx, ch in enumerate(raw):
        if ch not in "{[":
            continue
        try:
            val, _ = decoder.raw_decode(raw, idx)
        except json.JSONDecodeError:
            continue
        if isinstance(val, dict):
            patch = val.get("patch")
            if isinstance(patch, str) and _looks_like_diff(patch):
                val["patch"] = normalize_patch(patch)
            return val
        return {"items": val}
    if _looks_like_diff(raw):
        return {"patch": normalize_patch(raw)}
    log.warning("LLM 响应无法解析为 JSON，已忽略前 200 字符：%s", raw[:200])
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
    produces_patches = True

    def __init__(self, settings: Settings) -> None:
        if not settings.llm_api_key:
            raise ValueError("未配置 REPOPILOT_LLM_API_KEY（或 OPENAI_API_KEY）")
        from langchain_openai import ChatOpenAI

        kwargs: dict[str, Any] = {
            "model": settings.llm_model,
            "temperature": settings.llm_temperature,
            "api_key": settings.llm_api_key,
            "timeout": settings.llm_timeout_s,
            "max_retries": settings.llm_max_retries,
            "max_tokens": settings.llm_max_tokens,
        }
        if settings.llm_base_url:
            kwargs["base_url"] = settings.llm_base_url
        self.model = ChatOpenAI(**kwargs)
        self.name = settings.llm_model
        self._tokens = _TokenCounter()
        self._local = threading.local()

    @property
    def tokens_used(self) -> int:
        return self._tokens.value()

    @property
    def last_tokens(self) -> int:
        """最近一次调用的 token 数。并发 run 各自线程读取，不会把别人的用量算进来。"""
        return int(getattr(self._local, "last", 0) or 0)

    def consume_last_tokens(self) -> int:
        """读取并清零最近一次调用用量，保证每次 LLM 调用只计费一次。"""
        n = self.last_tokens
        self._local.last = 0
        return n

    def _account(self, prompt: str, resp_content: str, usage: dict | None,
                 metadata: dict | None = None) -> int:
        real = 0
        if usage:
            real = int(usage.get("input_tokens", 0) or 0) + int(usage.get("output_tokens", 0) or 0)
        if real == 0 and metadata:
            token_usage = metadata.get("token_usage") or metadata.get("usage") or {}
            if isinstance(token_usage, dict):
                real = int(token_usage.get("prompt_tokens", 0) or 0) + \
                    int(token_usage.get("completion_tokens", 0) or 0)
        n = real if real > 0 else est_tokens(prompt) + est_tokens(resp_content)
        self._tokens.add(n)
        self._local.last = n
        return n

    def text(self, prompt: str, system: str | None = None) -> str:
        msgs = ([("system", system)] if system else []) + [("user", prompt)]
        resp = self.model.invoke(msgs)
        usage = getattr(resp, "usage_metadata", None) or None
        metadata = getattr(resp, "response_metadata", None) or None
        self._account(prompt, str(resp.content), usage, metadata)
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
    produces_patches = False

    def __init__(self, script: dict[str, str] | None = None) -> None:
        self.script = script or {}
        self._tokens = _TokenCounter()
        self._local = threading.local()

    @property
    def tokens_used(self) -> int:
        return self._tokens.value()

    @property
    def last_tokens(self) -> int:
        return int(getattr(self._local, "last", 0) or 0)

    def consume_last_tokens(self) -> int:
        n = self.last_tokens
        self._local.last = 0
        return n

    def text(self, prompt: str, system: str | None = None) -> str:
        for key, val in self.script.items():
            if key in prompt or key in (system or ""):
                n = est_tokens(prompt) + est_tokens(val)
                self._tokens.add(n)
                self._local.last = n
                return val
        self._local.last = est_tokens(prompt)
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
