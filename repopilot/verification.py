"""验证基准与判定规则。

测试文件构成验证基准（oracle）：写工具只接受源码路径，执行测试前基线测试文件
从 HEAD 恢复，判定只承认测试运行器确认实际执行且全部通过的结果。
"""
from __future__ import annotations

import re
from typing import TYPE_CHECKING

from .languages import is_test_path

if TYPE_CHECKING:
    from .sandbox.base import RunResult

_DIFF_PATH = re.compile(r"^(?:---|\+\+\+)\s+(\S+)")
_DIFF_GIT = re.compile(r"^diff --git a/(\S+) b/(\S+)")
_RENAME = re.compile(r"^(?:rename|copy) (?:from|to) (.+)$")


def is_test_baseline(rel: str) -> bool:
    """相对路径属于测试基线文件。"""
    return is_test_path(str(rel).replace("\\", "/"))


def _raw_diff_paths(patch: str):
    """逐个产出补丁头里的原始路径（保留 a/ b/ 前缀与 /dev/null）。"""
    for line in (patch or "").splitlines():
        match = _DIFF_PATH.match(line)
        if match:
            yield match.group(1)
        match = _DIFF_GIT.match(line)
        if match:
            yield from match.groups()
        match = _RENAME.match(line)
        if match:
            yield match.group(1).strip()


def diff_paths(patch: str) -> list[str]:
    """补丁涉及的全部相对路径，按出现顺序去重并跳过 /dev/null。"""
    found: list[str] = []
    for raw in _raw_diff_paths(patch):
        if raw == "/dev/null":
            continue
        name = raw[2:] if raw.startswith(("a/", "b/")) else raw
        if name and name not in found:
            found.append(name)
    return found


def diff_test_paths(patch: str) -> list[str]:
    """补丁中触及测试基线的路径，按出现顺序去重。"""
    return [name for name in diff_paths(patch) if is_test_baseline(name)]


def judge(result: "RunResult") -> tuple[bool, str]:
    """验证判定：返回 (是否通过, 未通过原因)。

    通过条件是运行器给出的 kind 为 passed 且退出码为 0；no_tests、timeout、
    unavailable、failed 等结果都判为未通过，退出码 0 单独不构成通过证据。
    """
    kind = getattr(result, "kind", "") or ""
    if getattr(result, "timed_out", False):
        return False, "验证执行超时"
    if kind == "no_tests":
        return False, "本次验证没有执行到任何测试用例"
    if kind == "passed" and getattr(result, "code", 1) == 0:
        return True, ""
    if kind == "unavailable":
        return False, "验证命令不可用"
    if kind == "invalid":
        return False, "验证目标非法"
    return False, f"验证未通过（kind={kind or 'unknown'}, exit={getattr(result, 'code', '?')}）"
