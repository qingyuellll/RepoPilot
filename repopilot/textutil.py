"""通用文本工具：标识符切分 + token 粗估。

为什么单独抽出来：BM25、向量化、ContextPacker 三处都必须用同一套切词，
否则同一段代码在三路的打分口径不一致，RRF 融合就失去意义。
"""
from __future__ import annotations

import re

_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|\d+|[\u4e00-\u9fff]+")
_CAMEL = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")
STOP = {
    "the", "a", "an", "is", "are", "was", "were", "be", "to", "of", "and", "or",
    "in", "on", "for", "with", "this", "that", "it", "as", "at", "by", "from",
    "self", "cls", "def", "return", "none", "true", "false", "import", "class",
}


def split_identifier(name: str) -> list[str]:
    """UserService.update_user → ['user','service','update','user']"""
    parts: list[str] = []
    for chunk in name.split("_"):
        for seg in _CAMEL.findall(chunk):
            parts.append(seg.lower())
    return parts


def tokenize(text: str, keep_stop: bool = False) -> list[str]:
    out: list[str] = []
    for m in _WORD.finditer(text):
        w = m.group(0)
        if "\u4e00" <= w[0] <= "\u9fff":
            # 中文按字二元组切：不分词的话"很久以前的记忆"会变成一个 token，
            # 任何局部 query 都匹配不上，记忆/BM25 会同时失效
            if len(w) <= 2:
                out.append(w)
            else:
                out.extend(w[i:i + 2] for i in range(len(w) - 1))
            continue
        if w[0].isalpha() and ("_" in w or any(c.isupper() for c in w[1:])):
            out.extend(split_identifier(w))
        else:
            out.append(w.lower())
    if keep_stop:
        return out
    return [t for t in out if t not in STOP and len(t) >= 2]


def normalize_patch(text: str) -> str:
    """统一补丁文本的换行边界：CRLF 转 LF，去掉首尾空白行，末尾保留一个换行。

    `git apply` 把缺少末尾换行的最后一行判为损坏（corrupt patch at line N）。
    模型返回的 diff 与直接输出的 fenced diff 经常没有末尾换行，这里在进入
    校验与落盘之前修正，让补丁解析只看内容本身。
    """
    body = (text or "").replace("\r\n", "\n").strip("\n")
    return f"{body}\n" if body else ""


def est_tokens(text: str) -> int:
    cn = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
    return cn + max(1, (len(text) - cn) // 4)


def clip(text: str, max_chars: int, tail: bool = False, marker: str | None = None) -> str:
    if len(text) <= max_chars:
        return text
    head = max_chars if not tail else max_chars // 3
    tail_len = 0 if not tail else max_chars - head
    m = marker or f"\n... [truncated {len(text) - max_chars} chars] ...\n"
    if tail:
        return text[:head] + m + text[-tail_len:]
    return text[:max_chars] + m
