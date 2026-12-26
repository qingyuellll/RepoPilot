"""LLM 输出解析：JSON 前后带解释、多个对象、直接 diff 三种形态。"""
from __future__ import annotations

from repopilot.agent.llm import _extract_json


def test_extract_json_handles_trailing_text():
    raw = '{"tool": "read_range", "args": {"path": "a.py"}} 说明文字'
    data = _extract_json(raw)
    assert data["tool"] == "read_range"
    assert data["args"]["path"] == "a.py"


def test_extract_json_picks_first_complete_object():
    raw = '{"patch": "x"} {"next": "y"}'
    assert _extract_json(raw) == {"patch": "x"}


def test_extract_json_accepts_direct_diff():
    raw = ("--- a/pkg/calc.py\n+++ b/pkg/calc.py\n@@ -1,1 +1,1 @@\n"
           "-x = 1\n+x = 2\n")
    data = _extract_json(raw)
    assert data["patch"].startswith("--- a/pkg/calc.py")


def test_extract_json_accepts_fenced_diff():
    raw = ("```diff\n--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n"
           "-1\n+2\n```")
    data = _extract_json(raw)
    assert data["patch"].startswith("--- a/a.py")


def test_extract_json_normalizes_patch_newlines():
    """补丁缺少末尾换行时补一个，CRLF 统一为 LF。"""
    direct = "--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-1\n+2"
    data = _extract_json(direct)
    assert data["patch"].endswith("\n"), repr(data["patch"])
    assert "\r" not in data["patch"]

    wrapped = '{"patch": "--- a/a.py\\r\\n+++ b/a.py\\r\\n@@ -1 +1 @@\\r\\n-1\\r\\n+2"}'
    data = _extract_json(wrapped)
    assert data["patch"].endswith("\n"), repr(data["patch"])
    assert "\r" not in data["patch"]
