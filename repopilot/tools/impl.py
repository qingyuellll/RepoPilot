"""13 个工具的实现。

所有写/执行类工具都只作用于 `ctx.sandbox.worktree`，从不触碰 `settings.repo_root`。
读类工具优先读 worktree（这样模型能看到自己刚打的补丁），worktree 不存在时回落仓库。
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

from ..constants import APPLIED, APPLY_FAILED, TOOL_ERROR
from ..logging import get_logger
from ..sandbox.base import RunResult
from ..textutil import clip
from .registry import ToolContext, number_lines

log = get_logger("repopilot.tools")

PY_TEST_TARGET_DEFAULT = "tests/"
TRACEBACK_FRAME = re.compile(r'File "([^"]+)", line (\d+), in (\S+)')


def _root(ctx: ToolContext) -> Path:
    if ctx.worktree and Path(ctx.worktree).exists():
        return Path(ctx.worktree)
    return ctx.settings.repo_root


def _py(ctx: ToolContext, module: str, *args: str) -> list[str]:
    if getattr(ctx.sandbox, "kind", "") == "docker":
        return ["python", "-m", module, *args]
    return [sys.executable, "-m", module, *args]


def _safe_path(ctx: ToolContext, rel: str) -> Path:
    root = _root(ctx)
    p = (root / rel).resolve()
    if not str(p).startswith(str(root.resolve())):
        raise ValueError("路径越界，拒绝访问")
    return p


def _warn(ctx: ToolContext, message: str) -> None:
    """工具内部降级/回退的可观测通道：写日志 + 推一条 warn 事件给前端。"""
    log.warning("%s", message)
    if ctx.emit:
        ctx.emit("warn", message=message)


# ---------------------------------------------------------------- 只读
def list_dir(ctx: ToolContext, path: str = ".") -> str:
    root = _root(ctx)
    base = (root / path).resolve()
    if not str(base).startswith(str(root.resolve())):
        return "[error] 路径越界"
    if not base.exists():
        return f"[error] 不存在: {path}"
    lines: list[str] = [f"{path}:"]
    count = 0
    for p in sorted(base.iterdir()):
        if p.name in ctx.settings.index_exclude_dirs:
            continue
        rel = p.relative_to(root).as_posix()
        if p.is_dir():
            lines.append(f"  [dir]  {rel}/")
            for sub in sorted(p.iterdir())[:12]:
                if sub.name in ctx.settings.index_exclude_dirs:
                    continue
                tag = " [test]" if sub.name.startswith("test") else ""
                lines.append(f"    - {sub.relative_to(root).as_posix()}{tag}")
        else:
            size = p.stat().st_size
            tag = " [test]" if (p.name.startswith("test_") or p.name.endswith("_test.py")) else ""
            lines.append(f"  [file] {rel}  {size}B{tag}")
        count += 1
        if count > 60:
            lines.append("  ... (更多省略)")
            break
    return "\n".join(lines)


def read_range(ctx: ToolContext, path: str, start: int = 1, end: int = 80) -> str:
    p = _safe_path(ctx, path)
    if not p.exists():
        return f"[error] 文件不存在: {path}"
    try:
        start = int(start)
        end = int(end)
    except (TypeError, ValueError):
        return "[error] start/end 必须是整数"
    lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
    start = max(1, start)
    end = min(max(start, end), len(lines), start + 400)   # 保序、夹在有效范围内、限制单次窗口
    if start > len(lines):
        return f"[error] start={start} 超出文件行数 {len(lines)}"
    seg = lines[start - 1:end]
    return f"{path}: {start}-{end} / {len(lines)}\n" + number_lines("\n".join(seg), start)


def grep_symbol(ctx: ToolContext, pattern: str) -> str:
    root = _root(ctx)
    try:
        rx = re.compile(pattern)
    except re.error:
        rx = re.compile(re.escape(pattern))
    hits: list[str] = []
    max_files = 500
    files = [p for p in root.rglob("*.py") if not (set(p.parts) & set(ctx.settings.index_exclude_dirs))]
    for p in files[:max_files]:
        try:
            text = p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if not rx.search(text):
            continue
        rel = p.relative_to(root).as_posix()
        for i, line in enumerate(text.splitlines(), start=1):
            if rx.search(line):
                hits.append(f"{rel}:{i}: {line.strip()[:140]}")
                if len(hits) >= 40:
                    return "\n".join(hits) + "\n... (命中过多，请缩小 pattern)"
    if len(files) > max_files:
        return "\n".join(hits) + f"\n... (已扫 {max_files}/{len(files)} 个文件，请用 search_repo 缩小范围)" if hits else \
            f"[no match] {pattern}（已扫 {max_files} 个文件）"
    return "\n".join(hits) if hits else f"[no match] {pattern}"


def find_references(ctx: ToolContext, symbol: str) -> str:
    rows = ctx.store.symbols_by_name(symbol.split(".")[-1], limit=5)
    if not rows:
        rows = ctx.store.symbols_like(symbol, limit=5)
    if not rows:
        return f"[no symbol] {symbol}"
    out: list[str] = [f"{symbol} 的定义:"]
    for r in rows:
        out.append(f"  {r['qualname']}  {r['file']}:{r['start']}-{r['end']}  [{r['kind']}]")
        refs = ctx.graph.callers(r["id"], depth=1)
        if refs:
            out.append("    引用方: " + ", ".join(ctx.graph.label(x) for x in refs[:10]))
        else:
            out.append("    引用方: (无静态引用)")
    return "\n".join(out)


def get_call_graph(ctx: ToolContext, symbol: str, depth: int = 1) -> str:
    rows = ctx.store.symbols_by_name(symbol.split(".")[-1], limit=1)
    if not rows:
        return f"[no symbol] {symbol}"
    sid = rows[0]["id"]
    out = [ctx.graph.ego_summary(sid)]
    if int(depth) > 1:
        weights = ctx.graph.expand([sid], depth=int(depth), max_nodes=40)
        chain = [(ctx.graph.label(n), round(w, 2)) for n, w in weights.items() if n != sid][:15]
        out.append("多跳邻居: " + ", ".join(f"{n}({w})" for n, w in chain))
    return "\n".join(out)


def search_repo(ctx: ToolContext, query: str) -> str:
    evs = ctx.retriever.search(query, k=6)
    if not evs:
        return f"[no hit] {query}"
    lines = [f"query: {query}  （命中 {len(evs)} 条，按融合分排序）"]
    for i, e in enumerate(evs, start=1):
        lines.append(f"{i}. {e.file}:{e.start}-{e.end}  {e.label}  route={e.route} score={e.score:.3f}")
        if e.reason:
            lines.append(f"     why: {e.reason}")
        first = (e.text or "").splitlines()[0][:120] if e.text else ""
        lines.append(f"     sig: {first}")
    return "\n".join(lines)


def get_diff(ctx: ToolContext) -> str:
    if ctx.sandbox is None:
        return "[error] 无沙箱"
    return ctx.sandbox.diff() or "(当前无改动)"


def git_log(ctx: ToolContext, path: str | None = None, n: int = 5) -> str:
    args = ["git", "log", f"-{int(n)}", "--pretty=format:%h %ad %s", "--date=short"]
    if path:
        args += ["--", path]
    p = subprocess.run(args, cwd=str(_root(ctx)), capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    return p.stdout.strip() or p.stderr.strip()[:400] or "(无提交历史)"


def sbfl_rank(ctx: ToolContext, test_target: str | None = None) -> str:
    """频谱定位（简化版 Ochiai）。

    有 coverage 时：跑失败测试并采集执行行，把"只在失败测试里被执行到"的行排前面。
    没有 coverage 时：解析 traceback 里的 File/line 帧，按出现次数排序。
    这是整个项目里性价比最高的定位信号——一次测试运行的成本，换接近 AST 检索的精度。
    """
    target = test_target or PY_TEST_TARGET_DEFAULT
    # coverage 的产物一律写到 worktree 外面：否则会被 git 当成未跟踪文件污染 patch，
    # 而且在 Windows 沙箱里删除这些文件还会触发安全删除回调
    tmp_dir = Path(ctx.settings.data_dir) / "tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    data_file = tmp_dir / "coverage.data"
    cov_json_path = tmp_dir / "coverage.json"
    cmd = _py(ctx, "coverage", "run", f"--data-file={data_file}", "-m", "pytest", "-x", "-q", target)
    res = ctx.sandbox.run(cmd, timeout=ctx.settings.sandbox_timeout_s)
    cov_json: dict = {}
    if res.code in (0, 1):
        c2 = ctx.sandbox.run(_py(ctx, "coverage", "json", f"--data-file={data_file}",
                                 "-o", str(cov_json_path), "-q"), timeout=120)
        if c2.code == 0 and cov_json_path.exists():
            try:
                cov_json = json.loads(cov_json_path.read_text(encoding="utf-8"))
            except Exception:  # noqa: BLE001
                cov_json = {}
    if res.code in (0, 1) and not cov_json:
        _warn(ctx, "SBFL：coverage 数据不可用（模块缺失或 --data-file 不兼容），回退到 traceback 帧定位")

    frames: dict[tuple[str, int], int] = {}
    for m in TRACEBACK_FRAME.finditer((res.err or "") + (res.out or "")):
        frames[(m.group(1), int(m.group(2)))] = frames.get((m.group(1), int(m.group(2))), 0) + 1

    lines: list[tuple[str, int, float, str]] = []
    root = Path(ctx.sandbox.worktree)
    for fname, info in (cov_json.get("files") or {}).items():
        try:
            rel = Path(fname).resolve().relative_to(root.resolve()).as_posix()
        except Exception:  # noqa: BLE001
            rel = fname
        executed = set(info.get("executed_lines") or [])
        for (f, ln), cnt in frames.items():
            if ln in executed and (f.endswith(rel) or rel.endswith(f)):
                lines.append((rel, ln, 2.0 + cnt, "traceback 帧 + 被执行"))
        if frames and any(r == rel for r, _ in frames):
            for ln in sorted(executed)[:40]:
                lines.append((rel, ln, 1.0, "失败测试覆盖"))

    if not lines:
        for (f, ln), cnt in sorted(frames.items(), key=lambda kv: -kv[1])[:15]:
            lines.append((f, ln, float(cnt), "traceback 帧"))
    if not lines:
        return f"[sbfl] 无法定位（测试未失败或 coverage 不可用）\n{res.summary(800)}"

    uniq: dict[tuple[str, int], tuple[str, int, float, str]] = {}
    for row in lines:
        key = (row[0], row[1])
        if key not in uniq or uniq[key][2] < row[2]:
            uniq[key] = row
    ranked = sorted(uniq.values(), key=lambda r: -r[2])[:15]
    out = ["[sbfl] 可疑位置（分高优先）:"]
    for rel, ln, score, why in ranked:
        sym = ""
        for r in ctx.store.chunks_by_file(rel):
            if r["start"] <= ln <= r["end"]:
                sym = ctx.store.symbol_labels([r["symbol_id"]]).get(r["symbol_id"], "")
                break
        out.append(f"  {score:5.2f}  {rel}:{ln}  {sym}   ({why})")
    return "\n".join(out)


# ---------------------------------------------------------------- 写
def apply_patch(ctx: ToolContext, patch: str) -> str:
    if not patch or "---" not in patch:
        return "[error] patch 不是 unified diff（需要 ---/+++/@@ 头）"
    if len(patch.encode("utf-8")) > ctx.settings.max_patch_bytes:
        return f"[error] 补丁超过 {ctx.settings.max_patch_bytes} 字节，视为失控，请拆小"
    root = _root(ctx)
    tmp = Path(ctx.sandbox.worktree if ctx.sandbox else root) / ".repopilot.patch"
    tmp.write_text(patch, encoding="utf-8")
    check = subprocess.run(["git", "apply", "--check", "--whitespace=fix", str(tmp)],
                           cwd=str(root), capture_output=True, text=True,
                           encoding="utf-8", errors="replace")
    if check.returncode != 0:
        tmp.unlink(missing_ok=True)
        return f"{APPLY_FAILED} git apply --check\n{check.stderr[:800]}"
    real = subprocess.run(["git", "apply", "--whitespace=fix", str(tmp)],
                          cwd=str(root), capture_output=True, text=True,
                          encoding="utf-8", errors="replace")
    tmp.unlink(missing_ok=True)
    if real.returncode != 0:
        return f"{APPLY_FAILED}\n{real.stderr[:800]}"
    return f"{APPLIED} 补丁已写入 {root}（共 {len(patch.splitlines())} 行）"


def create_file(ctx: ToolContext, path: str, content: str) -> str:
    p = _safe_path(ctx, path)
    if p.exists():
        return f"[error] 文件已存在: {path}（请用 apply_patch）"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")
    return f"[created] {path} ({len(content.splitlines())} 行)"


# ---------------------------------------------------------------- 执行
def execute_test(ctx: ToolContext, target: str | None = None) -> RunResult:
    """结构化的测试执行结果。verify 节点用 `.ok` 判断，绝不解析字符串。"""
    target = target or PY_TEST_TARGET_DEFAULT
    return ctx.sandbox.run(_py(ctx, "pytest", "-x", "-q", target),
                           timeout=ctx.settings.sandbox_timeout_s)


def execute_lint(ctx: ToolContext) -> RunResult:
    """结构化的静态检查结果：ruff 可用则以其为准，否则 compileall 兜底。"""
    res = ctx.sandbox.run(_py(ctx, "ruff", "check", "."), timeout=60)
    if res.code in (0, 1) and "No module named" not in (res.err or ""):
        return res
    return ctx.sandbox.run(_py(ctx, "compileall", "-q", "."), timeout=90)


def run_test(ctx: ToolContext, target: str | None = None) -> str:
    """工具版：返回给 LLM 的文本。结构化结果由 verify 节点直接用 execute_test。"""
    res = execute_test(ctx, target)
    ctx.state.setdefault("test_runs", []).append(
        {"target": target or PY_TEST_TARGET_DEFAULT, "code": res.code, "timed_out": res.timed_out})
    return res.summary()


def run_lint(ctx: ToolContext) -> str:
    res = ctx.sandbox.run(_py(ctx, "ruff", "check", "."), timeout=60)
    if res.code in (0, 1) and "No module named" not in (res.err or ""):
        return res.summary(2000)
    fallback = ctx.sandbox.run(_py(ctx, "compileall", "-q", "."), timeout=90)
    return "[lint: compileall 兜底]\n" + fallback.summary(1500)
