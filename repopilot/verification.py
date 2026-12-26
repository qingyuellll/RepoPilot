"""验证基准与判定规则。

测试文件构成验证基准（oracle）：写工具只接受源码路径，执行测试前基线测试文件
从 HEAD 恢复，判定只承认测试运行器确认实际执行且全部通过的结果。
"""
from __future__ import annotations

from typing import TYPE_CHECKING

from .languages import is_test_path

if TYPE_CHECKING:
    from .sandbox.base import RunResult


def is_test_baseline(rel: str) -> bool:
    """相对路径属于测试基线文件。"""
    return is_test_path(str(rel).replace("\\", "/"))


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
