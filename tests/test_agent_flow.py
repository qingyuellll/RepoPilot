"""状态机语义：act 的收敛路由与 finalize 的真实终态。"""
from __future__ import annotations

from types import SimpleNamespace

from repopilot.agent.nodes import AgentRuntime


class _Sandbox:
    def __init__(self, patch: str) -> None:
        self._patch = patch

    def diff(self) -> str:
        return self._patch


class _Memory:
    def write(self, *_args, **_kwargs) -> None:
        return None


class _Span:
    def __enter__(self) -> "_Span":
        return self

    def __exit__(self, *_exc) -> None:
        return None

    def set(self, **_kwargs) -> None:
        return None


class _Tracer:
    def span(self, *_args, **_kwargs) -> _Span:
        return _Span()


def _runtime(patch: str = "", produces_patches: bool = True) -> AgentRuntime:
    rt = AgentRuntime.__new__(AgentRuntime)   # 只测纯状态逻辑，不装配索引/沙箱
    rt.s = SimpleNamespace()
    rt.sandbox = _Sandbox(patch)
    rt.llm = SimpleNamespace(produces_patches=produces_patches)
    rt.memory = _Memory()
    rt.tracer = _Tracer()
    rt.runner = None
    return rt


def _state(**overrides):
    base = {
        "issue": "测试失败", "candidates": [], "steps": 3, "last_test_ok": False,
        "apply_error": "", "give_up": "", "pending_action": {},
    }
    base.update(overrides)
    return base


def test_route_after_act_prefers_pending_patch():
    rt = _runtime()
    assert rt.route_after_act(_state(pending_action={"kind": "patch", "patch": "x"})) == "apply"


def test_route_after_act_reflects_before_giving_up():
    rt = _runtime()
    assert rt.route_after_act(_state()) == "reflect"


def test_route_after_act_finalizes_when_given_up():
    rt = _runtime()
    assert rt.route_after_act(_state(give_up="连续 2 轮没有产出")) == "finalize"


def test_finalize_reports_gave_up_without_patch():
    rt = _runtime(patch="", produces_patches=True)
    out = rt.finalize(_state(give_up="连续 2 轮没有提出写操作"))
    assert out["status"] == "gave_up"
    assert out["error"]


def test_finalize_reports_failure_without_patch():
    rt = _runtime(patch="", produces_patches=True)
    out = rt.finalize(_state())
    assert out["status"] == "failed"
    assert out["error"]


def test_finalize_reports_ok_only_with_patch_and_passing_tests():
    rt = _runtime(patch="--- a/x\n+++ b/x\n", produces_patches=True)
    out = rt.finalize(_state(last_test_ok=True))
    assert out["status"] == "ok"


def test_finalize_reports_failure_when_patch_does_not_fix_tests():
    rt = _runtime(patch="--- a/x\n+++ b/x\n", produces_patches=True)
    out = rt.finalize(_state(last_test_ok=False))
    assert out["status"] == "failed"


def test_finalize_no_change_means_tests_pass_without_edit():
    rt = _runtime(patch="", produces_patches=True)
    out = rt.finalize(_state(last_test_ok=True))
    assert out["status"] == "no_change"


def test_finalize_unavailable_llm_keeps_degraded_signal():
    rt = _runtime(patch="", produces_patches=False)
    out = rt.finalize(_state())
    assert out["status"] == "unavailable_llm"
