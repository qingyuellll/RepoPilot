"""检索层：四路召回各自有效，融合后排序优于单路。"""
from __future__ import annotations

from repopilot.retriever.api import Retriever
from repopilot.retriever.symbol_route import extract_identifiers

ISSUE = "test_discount_100_at_20 失败：apply_discount(100, 20) 返回 1980.0，期望 80.0"


def test_identifier_extraction():
    names, files = extract_identifiers("`pkg/calc.py` 里的 apply_discount 与 UserService.update")
    assert "apply_discount" in names
    assert "UserService.update" in names
    assert "pkg/calc.py" in files


def test_symbol_route_hits_source_file(built_index):
    rt = Retriever(built_index)
    files = [h.file for h in rt.locate(ISSUE, top_files=5)]
    assert "pkg/calc.py" in files
    # 失败测试本身应被降级为上下文，不该排在第一位
    assert files[0] != "tests/test_calc.py", files


def test_graph_route_adds_recall(built_index):
    rt = Retriever(built_index)
    base = {e.chunk_id for e in rt.search(ISSUE, k=12, routes=("symbol", "vector"))}
    with_graph = {e.chunk_id for e in rt.search(ISSUE, k=12, routes=("symbol", "vector", "graph"))}
    assert with_graph - base, "图扩展必须带来新的候选，否则这一路是白加的"


def test_graph_needs_symbol_anchor(built_index):
    """设计约束：没有精确锚点时图一路应当空转，而不是沿公共边扩散到全仓。"""
    rt = Retriever(built_index)
    cands = rt.candidates("某个完全没有标识符的中文描述", routes=("vector", "graph"))
    assert cands.get("graph", []) == [], "无符号锚点时图扩展必须返回空"


def test_fusion_is_better_than_vector_only(built_index):
    from repopilot.eval.runner import eval_retrieval

    cases = [{"id": "c1", "issue": ISSUE, "gold_files": ["pkg/calc.py"]},
             {"id": "c2", "issue": "checkout(100, 'vip') 返回负数", "gold_files": ["pkg/calc.py", "pkg/service.py"]}]
    vec_only = eval_retrieval(built_index, cases, routes=("vector",))
    full = eval_retrieval(built_index, cases)
    assert full["mrr"] >= vec_only["mrr"], (full, vec_only)
    assert full["hit@5"] >= vec_only["hit@5"]


def test_packer_respects_budget(built_index):
    rt = Retriever(built_index)
    ctx, used = rt.context(ISSUE, budget=400)
    assert "<body>" in ctx
    assert len(ctx) < 8000, "预算裁剪失效会把整个仓库塞进 prompt"
    assert rt.packer.map_budget > 0
