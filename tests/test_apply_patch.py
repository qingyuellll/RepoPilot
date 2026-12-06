"""补丁应用：模型给出的 hunk 行数偏差由 git --recount 兜底。"""
from __future__ import annotations

from repopilot.constants import APPLIED
from repopilot.sandbox.base import WorktreeSandbox
from repopilot.tools import registry as tools_reg
from repopilot.tools.registry import ToolContext

apply_patch = tools_reg.TOOLS["apply_patch"]


def test_apply_patch_recounts_hunk_headers(demo_settings):
    sb = WorktreeSandbox(demo_settings, run_id="regress-apply-01")
    try:
        sb.setup()
        ctx = ToolContext(
            settings=demo_settings, store=None, graph=None,
            sandbox=sb, retriever=None, worktree=sb.worktree,
        )
        # 头写 -5,9 而正文只有 6 行；git 默认报 corrupt patch，--recount 按正文重算。
        patch = (
            "--- a/pkg/calc.py\n"
            "+++ b/pkg/calc.py\n"
            "@@ -5,9 +5,9 @@\n"
            " \n"
            " def apply_discount(price: float, rate: float) -> float:\n"
            '     """按百分比打折。rate=20 表示减价 20%。"""\n'
            "-    return price - price * rate\n"
            "+    return price - price * rate / RATE_SCALE\n"
            " \n"
            " \n"
        )
        out = apply_patch(ctx, patch=patch)
        assert out.startswith(APPLIED), out
        text = (sb.worktree / "pkg" / "calc.py").read_text(encoding="utf-8")
        assert "price * rate / RATE_SCALE" in text
    finally:
        sb.cleanup()
