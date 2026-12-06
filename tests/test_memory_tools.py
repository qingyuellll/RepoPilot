"""记忆层：衰减、召回增强、事实抽取；工具层：路由与 ACI 输出。"""
from __future__ import annotations

import sqlite3
import time

from repopilot.eval.runner import eval_tool_routing
from repopilot.memory.mem0_lite import Mem0Lite
from repopilot.memory.memorybank import MemoryBank
from repopilot.tools.registry import TOOLS, aci_clip, select_tools


def test_memorybank_recall_and_boost(store):
    bank = MemoryBank(store, half_life_h=72)
    mid = bank.write("修复 auth 时先改 token 校验再改中间件，第二次测试才通过", kind="episode")
    hits = bank.recall("auth token 校验", k=3)
    assert hits and hits[0].id == mid
    row = next(r for r in store.list_memories(limit=50) if r["id"] == mid)
    assert row["strength"] > 1.0, "被召回后强度应提升（间隔重复）"


def test_memorybank_decay_lowers_retention(store):
    bank = MemoryBank(store, half_life_h=1)
    mid = bank.write("很久以前的一条记忆", kind="episode")
    before = next(h for h in bank.recall("很久以前", k=3) if h.id == mid).retention

    conn = sqlite3.connect(store.db_path)
    conn.execute("UPDATE memories SET last_access=?, strength=1.0 WHERE id=?",
                 (time.time() - 24 * 3600, mid))
    conn.commit()
    conn.close()

    row = next(r for r in store.list_memories(limit=50) if r["id"] == mid)
    after = bank._retention(row)
    assert after < before / 100, "半衰期 1 小时，24 小时后保留率必须下降两个数量级以上"


def test_mem0_extracts_test_command(store):
    m = Mem0Lite(store)
    ids = m.add("这个仓库跑测试用 pytest -k unit，不要跑全量")
    assert ids, "规则抽取应该抓到 test_cmd"
    facts = m.search("pytest", k=5)
    assert any("pytest" in f.content for f in facts)
    # query 无词面重合时，render 仍应带上基础设施事实（否则每一轮都要重新问"怎么跑测试"）
    assert "pytest" in m.render("这个功能怎么实现", k=3)


def test_tool_registry_and_stage_routing():
    assert len(TOOLS) >= 13
    locate_tools = select_tools("locate")
    act_tools = select_tools("act")
    assert "write" not in {t.level for t in locate_tools}, "写操作不该出现在 locate 阶段"
    assert {t.name for t in locate_tools} >= {"search_repo", "read_range", "grep_symbol"}
    assert not any(t.level == "write" for t in act_tools), "act 只读，写工具必须在 apply 节点"
    apply_tools = select_tools("apply")
    assert {t.name for t in apply_tools} >= {"apply_patch", "create_file", "skill_apply_patch"}


def test_aci_clip_keeps_head_and_tail():
    text = "A" * 5000 + "B" * 200 + "C" * 5000
    out = aci_clip(text, max_chars=1000)
    assert out.startswith("A")
    assert out.count("C") > 100, "尾部内容必须保留"
    assert "[截断" in out and "HINT" in out and len(out) < len(text) / 2


def test_tool_routing_cost_measured(built_index):
    out = eval_tool_routing(built_index)
    assert out["all_tokens"] > 0
    for stage, row in out["by_stage"].items():
        assert row["tokens"] < out["all_tokens"], f"{stage} 的路由没有省 token"
