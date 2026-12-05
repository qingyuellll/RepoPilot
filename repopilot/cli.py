"""命令行入口：`python -m repopilot.cli <cmd>`。

刻意不用 typer/click：一个 argparse 就够，少一个依赖。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import Settings


def cmd_index(a: argparse.Namespace) -> int:
    from .indexer.builder import IndexBuilder

    s = Settings.load(a.repo, a.data)
    b = IndexBuilder(s)
    rep = b.full_rebuild() if a.full else b.incremental()
    print(json.dumps(rep.as_dict(), ensure_ascii=False, indent=2))
    return 0


def cmd_verify(a: argparse.Namespace) -> int:
    from .indexer.builder import IndexBuilder

    s = Settings.load(a.repo, a.data)
    print(json.dumps(IndexBuilder(s).verify(), ensure_ascii=False, indent=2))
    return 0


def cmd_index_serve(a: argparse.Namespace) -> int:
    from .indexer.service import main as service_main

    argv = ["--repo", str(Settings.load(a.repo, a.data).repo_root)]
    if a.data:
        argv += ["--data", a.data]
    if a.once:
        argv.append("--once")
    return service_main(argv)


def cmd_ask(a: argparse.Namespace) -> int:
    from .agent.graph import AgentRunner

    s = Settings.load(a.repo, a.data)
    runner = AgentRunner(s)
    try:
        run_id, final = runner.run(a.issue, a.test, strategy=a.strategy,
                                   routes=tuple(a.routes.split(",")))
    except RuntimeError as exc:
        print(f"[error] {exc}", file=sys.stderr)
        print("[hint] 本地跑可用 REPOPILOT_SANDBOX=subprocess，或启动 Docker Desktop。", file=sys.stderr)
        return 1
    print(f"run_id={run_id}  status={final.get('status')}  steps={final.get('steps')}  "
          f"tokens={final.get('tokens')}")
    print("候选文件:")
    for c in final.get("candidates", []):
        print(f"  {c['score']:>7.4f}  {c['file']}  routes={c['routes']}")
    if final.get("notes"):
        print("复盘:")
        for n in final["notes"][-3:]:
            print(f"  - {n}")
    if final.get("patch"):
        print("\n--- patch ---")
        print(final["patch"][:4000])
    return 0


def cmd_serve(a: argparse.Namespace) -> int:
    import uvicorn

    from .api.main import create_app

    s = Settings.load(a.repo, a.data)
    uvicorn.run(create_app(s), host=a.host, port=a.port, log_level="info")
    return 0


def cmd_eval(a: argparse.Namespace) -> int:
    from .eval.ablations import run_all

    s = Settings.load(a.repo, a.data)
    run_all(s, modes=a.modes.split(","), dataset=a.dataset, limit=a.limit)
    return 0


def cmd_traces(a: argparse.Namespace) -> int:
    from .trace import list_traces, read_trace

    s = Settings.load(a.repo, a.data)
    if a.trace_id:
        spans = read_trace(s.trace_dir / f"{a.trace_id}.jsonl")
        for sp in spans:
            indent = "  " * sp.get("depth", 0)
            print(f"{indent}{sp['name']:<32} {sp.get('duration_ms', 0):>9.1f}ms  "
                  f"{sp.get('status')}  {json.dumps(sp.get('attributes', {}), ensure_ascii=False)[:120]}")
        return 0
    for t in list_traces(s.trace_dir, a.limit):
        print(f"{t['trace_id']}  {t['start_ns']}")
    return 0


def cmd_memory(a: argparse.Namespace) -> int:
    from .indexer.store import Store
    from .memory.mem0_lite import Mem0Lite
    from .memory.memorybank import MemoryBank

    s = Settings.load(a.repo, a.data)
    store = Store(s.db_path)
    bank = MemoryBank(store, s.memorybank_half_life_h)
    print("== 情节记忆（MemoryBank，带衰减） ==")
    for m in store.list_memories(limit=20):
        print(f"  [{m['kind']}] {m['text'][:120]}")
    print("\n== 事实记忆（mem0 风格） ==")
    for f in Mem0Lite(store).get_all(20):
        print(f"  ({f.subject}) {f.content}")
    if a.query:
        print("\n== recall ==")
        print(bank.render(a.query, k=5))
    return 0


def cmd_tools(a: argparse.Namespace) -> int:
    from .eval.runner import eval_tool_routing
    from .tools.registry import describe_registry

    print(describe_registry())
    print()
    print(json.dumps(eval_tool_routing(Settings.load(a.repo, a.data)), ensure_ascii=False, indent=2))
    return 0


def cmd_make_demo(a: argparse.Namespace) -> int:
    from scripts.make_demo_repo import main as demo_main

    return demo_main(["--out", a.out])


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="repopilot", description="仓库级代码维护 Agent")
    ap.add_argument("--repo", default=None, help="目标仓库（默认 $REPOPILOT_REPO 或 .）")
    ap.add_argument("--data", default=None, help="数据目录（默认 <repo>/.repopilot）")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("index", help="建索引（默认增量）")
    p.add_argument("--full", action="store_true")
    p.set_defaults(fn=cmd_index)

    p = sub.add_parser("verify", help="校验 index_version 一致性")
    p.set_defaults(fn=cmd_verify)

    p = sub.add_parser("index-serve", help="以独立进程常驻（增量 + 定时全量）")
    p.add_argument("--once", action="store_true")
    p.set_defaults(fn=cmd_index_serve)

    p = sub.add_parser("ask", help="跑一次任务")
    p.add_argument("issue")
    p.add_argument("--test", default="tests/")
    p.add_argument("--strategy", default="rewoo_react_reflexion")
    p.add_argument("--routes", default="symbol,bm25,vector,graph")
    p.set_defaults(fn=cmd_ask)

    p = sub.add_parser("serve", help="启 HTTP + SSE 服务")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.set_defaults(fn=cmd_serve)

    p = sub.add_parser("eval", help="跑消融并出报告")
    p.add_argument("--modes", default="retrieval,tool,strategy")
    p.add_argument("--dataset", default=None)
    p.add_argument("--limit", type=int, default=5)
    p.set_defaults(fn=cmd_eval)

    p = sub.add_parser("traces", help="列出 / 回放 trace")
    p.add_argument("trace_id", nargs="?", default=None)
    p.add_argument("--limit", type=int, default=20)
    p.set_defaults(fn=cmd_traces)

    p = sub.add_parser("memory", help="查看记忆")
    p.add_argument("--query", default=None)
    p.set_defaults(fn=cmd_memory)

    p = sub.add_parser("tools", help="查看工具注册表与路由成本")
    p.set_defaults(fn=cmd_tools)

    p = sub.add_parser("make-demo", help="生成可跑的示例仓库与评测集")
    p.add_argument("--out", default="examples/demo_repo")
    p.set_defaults(fn=cmd_make_demo)
    return ap


def main(argv: list[str] | None = None) -> int:
    ap = build_parser()
    a = ap.parse_args(argv)
    return int(a.fn(a))


if __name__ == "__main__":
    sys.exit(main())
