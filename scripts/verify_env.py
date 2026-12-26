"""在真实沙箱环境里验证 runner：解析命令、执行测试、输出分类结果。

用法示例：
    python scripts/verify_env.py --repo D:/study/repopilot-verify/go-demo \
        --image golang:1.23-alpine

脚本只读取目标仓库并在 worktree 副本里执行测试，不修改目标仓库工作区。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from repopilot.config import Settings
from repopilot.sandbox.base import DockerSandbox
from repopilot.tools.impl import execute_lint, execute_test
from repopilot.tools.registry import ToolContext
from repopilot.tools.testcmd import detect_project, resolve_lint_command, resolve_test_command


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Docker 沙箱 runner 真实验证")
    ap.add_argument("--repo", required=True, help="目标仓库根目录")
    ap.add_argument("--image", required=True, help="容器镜像，例如 golang:1.23-alpine")
    ap.add_argument("--network", default="none", choices=("none", "host"))
    ap.add_argument("--target", default="", help="测试目标；留空按构建文件自动选择")
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--lint", action="store_true", help="同时执行编译检查")
    args = ap.parse_args(argv)

    repo = Path(args.repo).expanduser().resolve()
    data = repo / ".repopilot-verify"
    settings = Settings.load(str(repo), str(data))
    settings.sandbox = "docker"
    settings.sandbox_image = args.image
    settings.sandbox_network = args.network
    settings.sandbox_timeout_s = args.timeout
    settings.validate()

    box = DockerSandbox(settings, run_id="verify")
    box.setup()
    ctx = ToolContext(settings=settings, store=None, graph=None, sandbox=box,
                      retriever=None, worktree=None)
    report: dict[str, object] = {
        "repo": str(repo),
        "image": args.image,
        "sandbox": box.kind,
        "sandbox_repo_dir": str(box.repo_dir),
        "worktree": str(box.worktree),
    }
    try:
        layout = detect_project(ctx, args.target)
        report["layout"] = {
            "base": str(layout.base),
            "marker": layout.marker,
            "runner": layout.runner,
            "lang": layout.lang,
        }
        tc = resolve_test_command(ctx, args.target or None)
        report["command"] = {
            "argv": list(tc.argv),
            "cwd": tc.cwd,
            "runner": tc.runner,
            "lang": tc.lang,
            "describe": tc.describe(),
        }
        res = execute_test(ctx, args.target or None)
        report["test"] = {
            "code": res.code,
            "timed_out": res.timed_out,
            "kind": res.kind,
            "ok": res.ok,
            "runner": res.runner,
            "command": res.command,
            "out_tail": (res.out or "")[-1500:],
            "err_tail": (res.err or "")[-1500:],
        }
        if args.lint:
            lint_tc = resolve_lint_command(ctx)
            lint_res = execute_lint(ctx)
            report["lint"] = {
                "command": [list(lint_tc.argv), lint_tc.cwd] if lint_tc else None,
                "code": lint_res.code,
                "kind": lint_res.kind,
                "out_tail": (lint_res.out or "")[-800:],
                "err_tail": (lint_res.err or "")[-800:],
            }
    finally:
        box.cleanup()
    print(json.dumps(report, ensure_ascii=False, indent=2))
    test = report.get("test") or {}
    return 0 if test.get("kind") in ("passed", "failed", "no_tests") else 2


if __name__ == "__main__":
    raise SystemExit(main())
