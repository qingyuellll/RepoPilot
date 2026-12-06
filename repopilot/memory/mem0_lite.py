"""mem0 风格的事实记忆（本地轻量实现，接口对齐 mem0 的 add/search/get_all）。

与 MemoryBank 的分工（这是两套不同的东西，不能混）：
- mem0      → **事实与偏好**："这个仓库的测试命令是 pytest -k unit"、"作者不用 type hints"。短、稳定、可覆盖更新。
- MemoryBank → **情节**："上次修 auth 时先改 token 校验再改中间件，第二次才通过"。长、会衰减、带时间语义。

合起来才是"长上下文优化"：事实层压缩维度，情节层保留过程。
"""
from __future__ import annotations

import re
import time
from dataclasses import dataclass

from ..indexer.store import Store
from ..indexer.models import short_id
from ..textutil import tokenize

FACT_RULES = [
    (re.compile(r"(?:test|测试)[^\n]{0,20}?(pytest[^\n，。;；]{0,60})", re.I), "test_cmd"),
    (re.compile(r"(?:python|解释器)\s*(?:版本)?\s*([0-9]+\.[0-9]+)"), "python_version"),
    (re.compile(r"(?:构建|build)[^\n]{0,10}(make[^\n，。;；]{0,40}|poetry[^\n，。;；]{0,40})", re.I), "build_cmd"),
    (re.compile(r"(?:不要|禁止|务必|必须)([^\n。；;]{2,60})"), "constraint"),
]


@dataclass(slots=True)
class Fact:
    id: str
    subject: str
    content: str
    updated: float


class Mem0Lite:
    def __init__(self, store: Store) -> None:
        self.store = store

    def add(self, text: str, subject: str = "repo", source: str = "auto") -> list[str]:
        """抽取事实。规则优先（可复现），有 LLM 时可再叠加一层抽取。"""
        text = (text or "").strip()[:10_000]
        if not text:
            return []
        subject = (subject or "repo").strip()[:80] or "repo"
        ids: list[str] = []
        for rx, subj in FACT_RULES:
            for m in rx.finditer(text):
                content = m.group(1).strip()
                if len(content) < 3:
                    continue
                fid = short_id("fact", subj, content[:80])
                self.store.add_fact(fid, subj if subj != "constraint" else f"{subject}:{subj}",
                                    content, source)
                ids.append(fid)
        return ids

    def add_fact(self, subject: str, content: str, source: str = "manual") -> str:
        subject = (subject or "repo").strip()[:80] or "repo"
        content = (content or "").strip()[:2000]
        if not content:
            raise ValueError("事实内容不能为空")
        fid = short_id("fact", subject, content[:80])
        self.store.add_fact(fid, subject, content, source)
        return fid

    def search(self, query: str, k: int = 5) -> list[Fact]:
        k = max(0, min(int(k), 50))
        if k == 0:
            return []
        q = set(tokenize(query or ""))
        scored: list[tuple[float, Fact]] = []
        for row in self.store.list_facts(limit=300):
            terms = set(tokenize(row["content"] + " " + (row["subject"] or "")))
            if not terms:
                continue
            rel = len(q & terms) / max(1, len(q))
            if rel <= 0:
                continue
            scored.append((rel, Fact(row["id"], row["subject"], row["content"], row["updated"] or 0)))
        scored.sort(key=lambda x: -x[0])
        return [f for _, f in scored[:k]]

    def get_all(self, limit: int = 100) -> list[Fact]:
        return [Fact(r["id"], r["subject"], r["content"], r["updated"] or 0)
                for r in self.store.list_facts(limit=max(1, min(int(limit), 1_000)))]

    def render(self, query: str, k: int = 5) -> str:
        facts = self.search(query, k=k)
        if not facts:
            # 兜底：事实层是"基础设施知识"（测试命令、构建方式），即使 query 没有词面重合也该带上
            facts = self.get_all(limit=min(k, 3))
        if not facts:
            return ""
        lines = ["<facts>"]
        for f in facts:
            lines.append(f"- ({f.subject}) {f.content}")
        lines.append("</facts>")
        return "\n".join(lines)

    def stale_hours(self) -> float:
        rows = self.store.list_facts(limit=1)
        if not rows:
            return 0.0
        return (time.time() - (rows[0]["updated"] or 0)) / 3600.0
