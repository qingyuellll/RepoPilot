"""图扩展召回：把"影响面"变成可检索的候选。

这是四条路里唯一一条向量永远拿不到的召回：
向量只能告诉你"这段代码和 query 像"，图能告诉你"这段代码被那 7 个地方调用"。

实现要点（都是踩过的坑）：
1. 只沿 calls / imports / inherits 走，不走 contains —— 否则一个类会把所有方法拖进来；
2. 跳数衰减 0.6^hop，2 跳以后基本只剩噪声；
3. 种子本身不重复计入（其它三路已经覆盖），只收跳数 ≥1 的新节点。
"""
from __future__ import annotations

from ..indexer.graph import CodeGraph
from ..indexer.store import Store


class GraphRoute:
    name = "graph"

    def __init__(self, store: Store, graph: CodeGraph) -> None:
        self.store = store
        self.graph = graph

    def search(self, seed_symbols: list[str], k: int = 15, depth: int = 2,
               max_nodes: int = 120) -> list[tuple[str, float, str]]:
        if not seed_symbols:
            return []
        weights = self.graph.expand(seed_symbols, depth=depth, max_nodes=max_nodes)
        seeds = set(seed_symbols)
        new_nodes = [(n, w) for n, w in weights.items() if n not in seeds and not n.startswith("file:")]
        if not new_nodes:
            return []

        chunk_of: dict[str, list[str]] = {}
        for sid in [n for n, _ in new_nodes]:
            for cid in self.store.chunk_ids_by_symbols([sid]):
                chunk_of.setdefault(cid, []).append(sid)

        scored: list[tuple[str, float, str]] = []
        for cid, sids in chunk_of.items():
            best = max(weights.get(s, 0.0) for s in sids)
            reason = "图扩展: " + self.graph.explain_path(
                self.graph.shortest_path(seed_symbols[0], sids[0], max_depth=depth + 2) or [seed_symbols[0], sids[0]]
            )
            scored.append((cid, round(best * 0.55, 4), reason))
        scored.sort(key=lambda x: -x[1])
        return scored[:k]
