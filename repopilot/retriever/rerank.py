"""重排：启发式为主，LLM 为辅。

为什么默认不开 LLM 重排：一次 listwise 重排就是一次 LLM 调用，
在 30 条评测 × 多组消融下会直接吃掉预算，而且结果不可复现。
启发式版本可复现、零成本，先把它做对；LLM 重排作为可选项留给消融实验。
"""
from __future__ import annotations

import re

from ..textutil import tokenize
from .base import Evidence

_TEST_HINT = re.compile(r"(写|添加|新增|补充)[^\n]{0,4}(测试|用例)|测试文件|test file|add a test", re.I)


def wants_test_change(query: str) -> bool:
    """用户是否明确要求动测试文件。检索与文件定位共用同一判定。"""
    return bool(_TEST_HINT.search(query))


def _overlap(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a)


def heuristic_rerank(ev: Evidence, query: str, rrf_score: float, seed_files: set[str],
                     is_test_file: bool) -> tuple[float, list[str]]:
    reasons: list[str] = []
    score = rrf_score * 100.0          # 把 RRF 拉到与启发式同量级

    q_terms = set(tokenize(query))
    name_terms = set(tokenize(ev.label))
    name_ov = _overlap(name_terms, q_terms)
    if name_ov > 0:
        score += name_ov * 2.0
        reasons.append(f"符号名重合 {name_ov:.2f}")

    if ev.file in seed_files:
        score += 0.6
        reasons.append("与高置信文件同文件")

    if is_test_file:
        if wants_test_change(query):
            score += 0.4
            reasons.append("query 涉及测试，测试文件加分")
        else:
            score -= 0.5
            reasons.append("测试文件降权")

    doc_ov = _overlap(set(tokenize(ev.text[:800])), q_terms)
    if doc_ov > 0.15:
        score += min(doc_ov, 0.5) * 2.0
        reasons.append(f"正文重合 {doc_ov:.2f}")

    if "graph" in ev.route.split("+"):
        score += 0.3
        reasons.append("来自图扩展（影响面）")

    return score, reasons


def llm_rerank(query: str, candidates: list[Evidence], llm, top_n: int = 8) -> list[Evidence]:
    """可选的 listwise 重排：把候选压成 (序号, 文件, 符号, 首行) 让模型排序。"""
    if not candidates or llm is None:
        return candidates[:top_n]
    listing = "\n".join(
        f"{i}. {e.file}:{e.start} {e.label} | {(e.text or '').splitlines()[0][:120]}"
        for i, e in enumerate(candidates)
    )
    prompt = (
        "你在做代码定位的重排。给定 issue 和候选代码片段，按相关性从高到低返回序号，"
        "只输出形如 [3,1,7] 的 JSON 数组，不要解释。\n\n"
        f"issue:\n{query[:1500]}\n\n候选:\n{listing}"
    )
    try:
        raw = llm.text(prompt)
        nums = [int(x) for x in re.findall(r"\d+", raw)]
        order = [n for n in nums if 0 <= n < len(candidates)]
        seen: set[int] = set()
        ranked = [candidates[n] for n in order if not (n in seen or seen.add(n))]
        ranked += [c for i, c in enumerate(candidates) if i not in seen]
        return ranked[:top_n]
    except Exception:  # noqa: BLE001 - 重排失败退回启发式结果
        return candidates[:top_n]
