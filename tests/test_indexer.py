"""索引层：符号抽取、边派生、增量 diff、版本一致性。"""
from __future__ import annotations

import time

from repopilot.indexer.builder import IndexBuilder
from repopilot.indexer.graph import CodeGraph


def test_symbols_extracted(built_index, store):
    names = {r["name"] for r in store.all_symbols()}
    assert {"apply_discount", "checkout", "member_rate", "CartRepository"} <= names
    assert store.stats()["chunks"] == store.stats()["vectors"], "向量必须与 chunk 一一对应"


def test_edges_derived_from_raw_refs(built_index, store):
    rows = store.all_symbols()
    calc = [r for r in rows if r["name"] == "apply_discount" and "legacy" not in r["file"]]
    assert calc, "示例仓库里应有 pkg/calc.py 的 apply_discount"
    g = CodeGraph(store)
    callers = [g.label(x) for x in g.callers(calc[0]["id"], depth=1)]
    assert any("checkout" in c or "legacy_discount" in c for c in callers), callers


def test_graph_expansion_cross_file(built_index, store):
    g = CodeGraph(store)
    rows = store.all_symbols()
    checkout = next(r for r in rows if r["name"] == "checkout")
    weights = g.expand([checkout["id"]], depth=2, max_nodes=50)
    labels = {g.label(n) for n in weights}
    assert "apply_discount" in labels, "2 跳内应能通过 calls 边到达 apply_discount"


def test_incremental_detects_change(built_index):
    b = IndexBuilder(built_index)
    repo = built_index.repo_root
    target = repo / "pkg" / "calc.py"
    before = b.store.get_meta("index_version")

    original = target.read_text(encoding="utf-8")
    try:
        target.write_text(original + "\n\ndef new_helper(x):\n    return x + 1\n", encoding="utf-8")
        time.sleep(0.01)
        rep = b.incremental()
        assert rep.modified == 1, rep.as_dict()
        names = {r["name"] for r in b.store.all_symbols()}
        assert "new_helper" in names, "增量必须把新符号抽出来"
        assert b.store.get_meta("index_version") != before
    finally:
        target.write_text(original, encoding="utf-8")
        time.sleep(0.01)
        b.incremental()


def test_verify_reports_inconsistency(built_index):
    b = IndexBuilder(built_index)
    target = built_index.repo_root / "pkg" / "utils.py"
    original = target.read_text(encoding="utf-8")
    try:
        target.write_text(original + "\n# touched\n", encoding="utf-8")
        # 让它被扫描到（mtime/size 都变了）
        rep = b.verify()
        assert rep["consistent"] is False
        assert any("utils.py" in p for p in rep["changed"])
    finally:
        target.write_text(original, encoding="utf-8")
        b.incremental()
    assert b.verify()["consistent"] is True
