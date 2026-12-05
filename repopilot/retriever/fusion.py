"""多路融合：RRF（Reciprocal Rank Fusion）。

为什么选 RRF 而不是加权分数相加：四路的分数尺度完全不同
（BM25 可到 20+，余弦在 [0,1]，符号路由是人工 1.0/0.85），
归一化会引入"每路分布不同"的隐性偏差；RRF 只看名次，天然免疫。
"""
from __future__ import annotations


def rrf(route_results: dict[str, list[tuple[str, float]]], k: int = 60) -> list[tuple[str, float, list[str]]]:
    """返回 [(doc_id, rrf_score, [命中的 route...])]，按分数降序。"""
    scores: dict[str, float] = {}
    hits: dict[str, list[str]] = {}
    for route, items in route_results.items():
        for rank, (doc_id, _score) in enumerate(items, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
            hits.setdefault(doc_id, []).append(route)
    out = [(doc_id, round(s, 6), hits[doc_id]) for doc_id, s in scores.items()]
    out.sort(key=lambda x: -x[1])
    return out


def coverage_bonus(routes: list[str], per_route: float = 0.15) -> float:
    """多路共同命中是强信号：2 路命中额外加权。"""
    return per_route * (len(set(routes)) - 1) if len(set(routes)) > 1 else 0.0
