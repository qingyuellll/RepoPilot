"""MemoryBank：带遗忘曲线的情节记忆。

论文里的核心不是"存"，而是"衰减 + 被召回时增强"：
  retention = exp(-Δt / half_life * ln2) * strength
  strength += boost （每次被召回）
这样"三个月前修过一次的坑"会自然沉底，"上周反复踩的坑"会浮上来。
这是长上下文优化里唯一能给出可测量指标（跨会话召回准确率）的部分。
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

from ..indexer.store import Store
from ..indexer.models import short_id
from ..textutil import tokenize


@dataclass(slots=True)
class MemoryHit:
    id: str
    kind: str
    text: str
    retention: float
    score: float
    strength: float = 1.0


class MemoryBank:
    def __init__(self, store: Store, half_life_h: float = 72.0, max_items: int = 500) -> None:
        self.store = store
        # 半衰期必须为正：0 会让 retention 恒为 0，所有记忆被立即判死
        self.half_life_h = max(0.1, float(half_life_h))
        self.max_items = max(1, int(max_items))

    def _retention(self, row) -> float:
        dt_h = max(0.0, (time.time() - (row["last_access"] or row["created"])) / 3600.0)
        decay = math.exp(-dt_h / self.half_life_h * math.log(2))
        return decay * float(row["strength"] or 1.0)

    def write(self, text: str, kind: str = "episode", tags: str = "", strength: float = 1.0) -> str:
        text = (text or "").strip()
        if not text:
            return ""
        mid = short_id(kind, text[:120])
        self.store.add_memory(mid, kind, text[:4000], strength=max(0.1, float(strength)),
                              tags=(tags or "")[:200])
        self._prune()
        return mid

    def _prune(self) -> None:
        rows = self.store.list_memories(limit=self.max_items * 2)
        if len(rows) <= self.max_items:
            return
        ranked = sorted(rows, key=self._retention)
        for r in ranked[: len(rows) - self.max_items]:
            self.store.delete_memory(r["id"])

    def recall(self, query: str, k: int = 5, kind: str | None = None,
               reinforce: bool = True) -> list[MemoryHit]:
        k = max(0, int(k))
        if k == 0:
            return []
        q = set(tokenize(query or ""))
        hits: list[MemoryHit] = []
        for row in self.store.list_memories(kind=kind, limit=self.max_items):
            terms = set(tokenize(row["text"]))
            rel = (len(q & terms) / len(q)) if q else 0.0
            if q and rel == 0:
                continue
            ret = self._retention(row)
            score = rel * 0.7 + ret * 0.3
            hits.append(MemoryHit(row["id"], row["kind"], row["text"], ret, score,
                                  float(row["strength"] or 1.0)))
        hits.sort(key=lambda h: -h.score)
        top = hits[:k]
        if reinforce:
            for h in top:                  # 被召回 → 强度提升（间隔重复）
                self.store.touch_memory(h.id, min(3.0, h.strength + 0.35))
        return top

    def render(self, query: str, k: int = 4, reinforce: bool = True) -> str:
        hits = self.recall(query, k=k, reinforce=reinforce)
        if not hits:
            return ""
        lines = ["<memory_bank>"]
        for h in hits:
            lines.append(f"- [{h.kind}] {h.text[:200]}  (retention={h.retention:.2f})")
        lines.append("</memory_bank>")
        return "\n".join(lines)
