"""命令行入口：`python -m repopilot.cli <cmd>`。

刻意不用 typer/click：一个 argparse 就够，少一个依赖。
所有子命令共用 `--repo/--data/--trust-repo-env`，配置加载失败时给出可读的错误而不是 traceback。
"""
from __future__ import annotations

import argparse
import json
import re
import sys

from .config import Settings

TRACE_ID_RE = re.compile(r"^[0-9a-f]{32}$")
STRATEGIES = frozenset({"react", "rewoo", "rewoo_react", "rewoo_react_reflexion"})
ROUTES = frozenset({"symbol", "bm25", "vector", "graph"})
EVAL_MODES = frozenset({"retrieval", "tool", "strategy"})


def _settings(a: argparse.Namespace) -> Settings:
    return Settings.load(a.repo, a.data, trust_repo_env=a.trust_repo_env)


def cmd_index(a: argparse.Namespace) -> int:
    from .indexer.builder import IndexBuilder

    s = _settings(a)
    b = IndexBuilder(s)
    rep = b.full_rebuild() if a.full else b.incremental()
    print(json.dumps(rep.as_dict(), ensure_ascii=False, indent=2))
    return 0


def cmd_verify(a: argparse.Namespace) -> int:
    from .indexer.builder import IndexBuilder

    s = _settings(a)
    report = IndexBuilder(s).verify()
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report.get("consistent") else 1


def cmd_index_serve(a: argparse.Namespace) -> int:
    from .indexer.service import IndexService

    IndexService(_settings(a)).serve(once=a.once)
    return 0


def cmd_ask(a: argparse.Namespace) -> int:
    from .agent.graph import AgentRunner

    s = _settings(a)
    if a.team:
        s.team_mode = True
    routes = tuple(r.strip() for r in a.routes.split(",") if r.strip())
    if not routes or set(routes) - ROUTES:
        print(f"[error] routes 只能包含 {sorted(ROUTES)}", file=sys.stderr)
        return 2
    if a.strategy not in STRATEGIES:
        print(f"[error] strategy 必须是 {sorted(STRATEGIES)} 之一", file=sys.stderr)
        return 2
    runner = AgentRunner(s)
    run_id, final = runner.run(a.issue, a.test, strategy=a.strategy, routes=routes)
    print(f"run_id={run_id}  status={final.get('status')}  steps={final.get('steps')}  "
          f"tokens={final.get('tokens')}")
    if final.get("error"):
        print(f"[error] {final['error']}", file=sys.stderr)
    print("候选文件:")
    for c in final.get("candidates", []):
        print(f"  {c.get('score', 0):>7.4f}  {c.get('file')}  routes={c.get('routes')}")
    if final.get("notes"):
        print("复盘:")
        for n in final["notes"][-3:]:
            print(f"  - {n}")
    if final.get("patch"):
        print("\n--- patch ---")
        print(final["patch"][:4000])
    status = final.get("status")
    if status in ("ok", "no_change"):
        return 0
    if status == "unavailable_llm":
        return 3
    return 1


def cmd_serve(a: argparse.Namespace) -> int:
    import uvicorn

    from .api.main import create_app

    s = _settings(a)
    uvicorn.run(create_app(s), host=a.host, port=a.port, log_level="info")
    return 0


def cmd_eval(a: argparse.Namespace) -> int:
    from .eval.ablations import run_all

    modes = [m.strip() for m in a.modes.split(",") if m.strip()]
    if not modes or set(modes) - EVAL_MODES:
        print(f"[error] modes 只能包含 {sorted(EVAL_MODES)}", file=sys.stderr)
        return 2
    if a.limit < 1:
        print("[error] --limit 必须 >= 1", file=sys.stderr)
        return 2
    s = _settings(a)
    run_all(s, modes=modes, dataset=a.dataset, limit=a.limit)
    return 0


def cmd_traces(a: argparse.Namespace) -> int:
    from .trace import list_traces, read_trace

    s = _settings(a)
    if a.trace_id:
        if not TRACE_ID_RE.match(a.trace_id):
            print("[error] trace_id 必须是 32 位十六进制", file=sys.stderr)
            return 2
        path = s.trace_dir / f"{a.trace_id}.jsonl"
        if not path.is_file():
            print(f"[error] trace 不存在: {a.trace_id}", file=sys.stderr)
            return 1
        spans = read_trace(path)
        for sp in spans:
            indent = "  " * sp.get("depth", 0)
            print(f"{indent}{sp['name']:<32} {sp.get('duration_ms', 0):>9.1f}ms  "
                  f"{sp.get('status')}  "
                  f"{json.dumps(sp.get('attributes', {}), ensure_ascii=False)[:120]}")
        return 0
    for t in list_traces(s.trace_dir, a.limit):
        print(f"{t['trace_id']}  {t['start_ns']}")
    return 0


def cmd_memory(a: argparse.Namespace) -> int:
    from .indexer.store import Store
    from .memory.mem0_lite import Mem0Lite
    from .memory.memorybank import MemoryBank

    s = _settings(a)
    store = Store(s.db_path)
    try:
        bank = MemoryBank(store, s.memorybank_half_life_h, max_items=s.memory_max_items)
        print("== 情节记忆（MemoryBank，带衰减） ==")
        for m in store.list_memories(limit=20):
            print(f"  [{m['kind']}] {m['text'][:120]}")
        print("\n== 事实记忆（mem0 风格） ==")
        for f in Mem0Lite(store).get_all(20):
            print(f"  ({f.subject}) {f.content}")
        if a.query:
            print("\n== recall ==")
            print(bank.render(a.query, k=5))
    finally:
        store.close()
    return 0


def cmd_tools(a: argparse.Namespace) -> int:
    from .eval.runner import eval_tool_routing
    from .tools.registry import describe_registry

    print(describe_registry())
    print()
    print(json.dumps(eval_tool_routing(_settings(a)), ensure_ascii=False, indent=2))
    return 0


def cmd_make_demo(a: argparse.Namespace) -> int:
    from scripts.make_demo_repo import main as demo_main

    argv = ["--out", a.out]
    if a.force:
        argv.append("--force")
    return demo_main(argv)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="repopilot", description="仓库级代码维护 Agent")
    ap.add_argument("--repo", default=None, help="目标仓库（默认 $REPOPILOT_REPO 或 .）")
    ap.add_argument("--data", default=None, help="数据目录（默认 <repo>/.repopilot）")
    ap.add_argument("--trust-repo-env", action="store_true",
                    help="允许读取目标仓库的 .env（默认只读用户级/显式指定的可信配置）")
    ap.add_argument("--debug", action="store_true", help="出错时打印 traceback")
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
    p.add_argument("--test", default="",
                   help="测试目标或完整命令；留空按构建文件自动选择（pytest/Maven/Gradle/go test）")
    p.add_argument("--strategy", default="rewoo_react_reflexion")
    p.add_argument("--routes", default="symbol,bm25,vector,graph")
    p.add_argument("--team", action="store_true", help="多 Agent 团队协作模式（Supervisor + 专家）")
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
    p.add_argument("--force", action="store_true", help="覆盖非示例目录")
    p.set_defaults(fn=cmd_make_demo)
    return ap


def _configure_stdio() -> None:
    """把 CLI 输出固定为 UTF-8。

    Windows 重定向到文件时，Python 使用系统代码页编码中文，日志文件里的字节
    与其他工具默认读取的 UTF-8 不一致，回放时显示乱码。这里让终端、管道与
    日志文件使用同一套 UTF-8 字节。
    """
    for stream in (sys.stdout, sys.stderr):
        if stream is None:
            continue
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            continue


def main(argv: list[str] | None = None) -> int:
    _configure_stdio()
    ap = build_parser()
    a = ap.parse_args(argv)
    try:
        return int(a.fn(a))
    except KeyboardInterrupt:
        print("\n[interrupted]", file=sys.stderr)
        return 130
    except Exception as exc:  # noqa: BLE001 - CLI 边界：给可读错误，调试时再展开
        if getattr(a, "debug", False):
            import traceback

            traceback.print_exc()
        print(f"[error] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
