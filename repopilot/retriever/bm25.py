"""BM25 稀疏召回。

自己实现而不用 rank_bm25：几十行的事，省一个依赖，还能自定义"代码感知切词"。
关键点：文档要带文件路径一起索引——issue 里常出现 `pkg/module.py` 这样的路径线索，
不带路径会白白丢掉最强的一种信号。
"""
from __future__ import annotations

import math
from collections import Counter

from ..textutil import tokenize


class BM25Index:
    def __init__(self, docs: list[tuple[str, str]], k1: float = 1.4, b: float = 0.72) -> None:
        self.k1, self.b = k1, b
        self.ids: list[str] = []
        self.docs: list[Counter[str]] = []
        self.lengths: list[int] = []
        df: Counter[str] = Counter()
        for cid, text in docs:
            toks = Counter(tokenize(text))
            self.ids.append(cid)
            self.docs.append(toks)
            self.lengths.append(sum(toks.values()))
            df.update(toks.keys())
        self.df = df
        self.n = len(self.ids)
        # 全空文档时 avgdl 为 0，公式会除零；用 1.0 兜底且不改变打分序。
        self.avgdl = (sum(self.lengths) / self.n) if self.n else 1.0
        if self.avgdl <= 0:
            self.avgdl = 1.0

    def search(self, query: str, k: int = 20) -> list[tuple[str, float]]:
        q = tokenize(query)
        if not q or not self.n or k <= 0:
            return []
        scores: list[tuple[str, float]] = []
        for i, toks in enumerate(self.docs):
            s = 0.0
            dl = self.lengths[i] or 1
            for term in q:
                tf = toks.get(term, 0)
                if not tf:
                    continue
                idf = math.log(1 + (self.n - self.df[term] + 0.5) / (self.df[term] + 0.5))
                s += idf * (tf * (self.k1 + 1)) / (tf + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
            if s > 0:
                scores.append((self.ids[i], s))
        scores.sort(key=lambda x: -x[1])
        return scores[:k]
