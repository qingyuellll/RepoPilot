"""13 个工具的实现。

所有写/执行类工具都只作用于 `ctx.sandbox.repo_dir`，从不触碰 `settings.repo_root`。
读类工具优先读 worktree（模型能看到自己刚打的补丁），worktree 不存在时回落仓库。
`repo_dir` 与索引使用同一套路径基准：`--repo` 指向子目录时，工具看到的也是子目录相对路径。

审计修复点：
1. 路径校验统一使用 `pathutil.resolve_under`，`/repo2` 不再被当成 `/repo` 的子目录。
2. 写工具必须存在 worktree 沙箱，且拒绝 `.git`、`.repopilot` 等内部路径。
3. `grep_symbol` 使用 `regex` 超时保护，非法正则明确报错；扫描规则与索引一致。
4. 补丁先解析路径再 `git apply`，临时文件写到 worktree 外面，避免污染工作区。
5. SBFL 产物按 run 隔离，Docker 内的 `/work` 路径会映射回仓库相对路径。
6. `run_test` 不再修改节点状态副本；测试结果只通过返回值传递。
7. 测试与编译命令按语言分派，支持 pytest / Maven / Gradle / go test / CTest / Make。
8. 测试文件属于验证基线：写工具只接受源码路径，执行测试前从 HEAD 恢复测试文件，
   补丁落盘后核对受保护路径的实际改动。
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING

from ..constants import APPLIED, APPLY_FAILED
from ..logging import get_logger
from ..pathutil import (INTERNAL_DIRS, INTERNAL_FILES, is_internal_rel, is_test_path,
                        iter_source_files, resolve_under)
from ..sandbox.base import RunResult, _safe_env
from ..textutil import normalize_patch
from ..verification import is_test_baseline
from .testcmd import (PYTEST_ISOLATION, TestCommand, UnsupportedRepo, classify,
                      clean_target, looks_like_command, py_module as _py,
                      resolve_lint_command, resolve_test_command)

if TYPE_CHECKING:
    from .registry import ToolContext

log = get_logger("repopilot.tools")

# registry 在模块加载时构建工具表并导入本模块，因此这里不反向导入 registry；
# ToolContext 只用于类型标注（延迟求值），number_lines 就放在实现侧。


TRACEBACK_FRAME = re.compile(r'File "([^"]+)", line (\d+), in (\S+)')
_DIFF_PATH = re.compile(r"^(?:---|\+\+\+)\s+(\S+)")
_DIFF_GIT = re.compile(r"^diff --git a/(\S+) b/(\S+)")
_RENAME = re.compile(r"^(?:rename|copy) (?:from|to) (.+)$")
_MAX_READ_BYTES = 4_000_000
_MAX_GREP_BYTES = 2_000_000
_TOTAL_GREP_BYTES = 32_000_000
_PROTECTED_PREFIXES = (
    ".github/workflows/", ".github/actions/", ".gitlab/", ".circleci/",
    ".azure-pipelines/", ".buildkite/",
)
_PROTECTED_NAMES = frozenset({
    ".gitlab-ci.yml", ".gitlab-ci.yaml", "jenkinsfile", "azure-pipelines.yml",
    "azure-pipelines.yaml", ".travis.yml", "appveyor.yml", "bitbucket-pipelines.yml",
    ".env", ".npmrc", ".pypirc", ".netrc", "credentials", "credentials.json",
    "id_rsa", "id_ed25519",
    # 仓库根目录会抢先于标准库与站点包被导入的影子模块，写工具只修改源码。
    "sitecustomize.py", "usercustomize.py", "pytest.py",
})
_PROTECTED_SUFFIXES = (".pem", ".key", ".p12", ".pfx")


def number_lines(text: str, start: int = 1) -> str:
    return "\n".join(f"{i:>5}| {line}" for i, line in enumerate(text.splitlines(), start=start))


def _root(ctx: ToolContext) -> Path:
    if ctx.worktree and Path(ctx.worktree).exists():
        return Path(ctx.worktree)
    if ctx.sandbox is not None:
        logical = getattr(ctx.sandbox, "repo_dir", None)
        if logical is not None and Path(logical).exists():
            return Path(logical)
        if Path(ctx.sandbox.worktree).exists():
            return Path(ctx.sandbox.worktree)
    return ctx.settings.repo_root


def _write_root(ctx: ToolContext) -> Path:
    if ctx.sandbox is None:
        raise ValueError("写操作需要沙箱")
    root = Path(getattr(ctx.sandbox, "repo_dir", ctx.sandbox.worktree))
    if not root.exists():
        raise ValueError("worktree 尚未创建，不能写文件")
    return root


def _protected_path(name: str) -> str | None:
    norm = name.replace("\\", "/")
    if is_test_baseline(norm):
        return f"测试文件由验证基线提供，写工具只修改源码: {name}"
    low = norm.lower()
    if low in _PROTECTED_NAMES:
        return f"受保护文件: {name}"
    if low.endswith(_PROTECTED_SUFFIXES):
        return f"受保护文件类型: {name}"
    if any(low.startswith(prefix) for prefix in _PROTECTED_PREFIXES):
        return f"受保护的 CI 目录: {name}"
    return None


def _safe_path(ctx: ToolContext, rel: str, *, writable: bool = False) -> Path:
    root = _write_root(ctx) if writable else _root(ctx)
    return resolve_under(root, rel)


def _warn(ctx: ToolContext, message: str) -> None:
    """工具内部降级/回退的可观测通道：写日志 + 推一条 warn 事件给前端。"""
    log.warning("%s", message)
    if ctx.emit:
        ctx.emit("warn", message=message)


def _git(cwd: Path, *args: str, timeout: float = 30.0) -> subprocess.CompletedProcess:
    git = shutil.which("git") or "git"
    return subprocess.run([git, *args], cwd=str(cwd), capture_output=True, text=True,
                          encoding="utf-8", errors="replace", timeout=timeout, env=_safe_env())


def _changed_worktree_paths(root: Path) -> list[str]:
    """工作区相对 HEAD 的改动路径与未跟踪文件，路径相对 root。"""
    out: list[str] = []
    tracked = _git(root, "-c", "core.quotepath=false", "diff", "--name-only",
                   "--relative", "--no-renames", "HEAD", "--", ".")
    if tracked.returncode == 0:
        out.extend(line for line in tracked.stdout.splitlines() if line)
    untracked = _git(root, "-c", "core.quotepath=false", "ls-files", "--others",
                     "--exclude-standard", "--", ".")
    if untracked.returncode == 0:
        out.extend(line for line in untracked.stdout.splitlines() if line)
    return out


def _protected_worktree_state(root: Path) -> dict[str, str]:
    """工作区中受保护路径的当前内容指纹。

    补丁落盘前后各取一次：受保护路径的指纹出现变化，说明本次落盘通过
    头解析之外的方式改到了验证基线，调用方据此回滚。
    """
    state: dict[str, str] = {}
    for rel in _changed_worktree_paths(root):
        if _protected_path(rel) is None:
            continue
        try:
            state[rel] = hashlib.sha256((root / rel).read_bytes()).hexdigest()
        except OSError:
            state[rel] = "missing"
    return state


# ---------------------------------------------------------------- 只读
def list_dir(ctx: ToolContext, path: str = ".") -> str:
    root = _root(ctx)
    try:
        base = resolve_under(root, path)
    except ValueError as exc:
        return f"[error] {exc}"
    if not base.exists():
        return f"[error] 不存在: {path}"
    if not base.is_dir():
        return f"[error] 不是目录: {path}"
    lines: list[str] = [f"{path}:"]
    count = 0
    try:
        entries = sorted(base.iterdir())
    except OSError as exc:
        return f"[error] 无法列目录: {exc}"
    for p in entries:
        if p.name in ctx.settings.index_exclude_dirs or p.name in INTERNAL_DIRS:
            continue
        if p.name.startswith("."):
            continue
        try:
            st = p.stat()
        except OSError:
            continue
        rel = p.relative_to(root).as_posix()
        if p.is_dir():
            lines.append(f"  [dir]  {rel}/")
            try:
                subs = sorted(p.iterdir())[:12]
            except OSError:
                subs = []
            for sub in subs:
                if sub.name in ctx.settings.index_exclude_dirs or sub.name.startswith("."):
                    continue
                tag = " [test]" if is_test_path(sub) else ""
                lines.append(f"    - {sub.relative_to(root).as_posix()}{tag}")
        else:
            tag = " [test]" if is_test_path(p) else ""
            lines.append(f"  [file] {rel}  {st.st_size}B{tag}")
        count += 1
        if count > 60:
            lines.append("  ... (更多省略)")
            break
    return "\n".join(lines)


def read_range(ctx: ToolContext, path: str, start: int = 1, end: int = 80) -> str:
    try:
        p = _safe_path(ctx, path)
    except ValueError as exc:
        return f"[error] {exc}"
    if not p.exists():
        return f"[error] 文件不存在: {path}"
    if not p.is_file():
        return f"[error] 不是文件: {path}"
    try:
        start = int(start)
        end = int(end)
    except (TypeError, ValueError):
        return "[error] start/end 必须是整数"
    try:
        if p.stat().st_size > _MAX_READ_BYTES:
            return f"[error] 文件超过 {_MAX_READ_BYTES} 字节，请用 grep_symbol 缩小范围"
        lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError as exc:
        return f"[error] 读取失败: {exc}"
    start = max(1, start)
    end = min(max(start, end), len(lines), start + 400)   # 保序、夹在有效范围内、限制单次窗口
    if start > len(lines):
        return f"[error] start={start} 超出文件行数 {len(lines)}"
    seg = lines[start - 1:end]
    return f"{path}: {start}-{end} / {len(lines)}\n" + number_lines("\n".join(seg), start)


def _compile_pattern(pattern: str):
    try:
        import regex as regex_mod
    except ImportError:
        regex_mod = None
    if regex_mod is not None:
        try:
            return regex_mod.compile(pattern, regex_mod.V1), regex_mod
        except regex_mod.error as exc:
            raise ValueError(f"正则非法: {exc}") from exc
    if len(pattern) > 500:
        raise ValueError("正则长度超过 500，请缩小 pattern")
    try:
        return re.compile(pattern), re
    except re.error as exc:
        raise ValueError(f"正则非法: {exc}") from exc


def grep_symbol(ctx: ToolContext, pattern: str) -> str:
    """逐行扫描并限制累计读取量。

    旧实现把每个文件整体读进内存、先做整文件预筛再逐行扫；命中前要遍历全文，
    2000 个文件的上限足以把一次工具调用拖到几十秒。逐行扫描在第一个命中后就
    继续按行前进，累计字节达到上限即停止，并明确告知模型缩小 pattern。
    """
    root = _root(ctx)
    try:
        rx, mod = _compile_pattern(pattern)
    except ValueError as exc:
        return f"[error] {exc}"
    hits: list[str] = []
    max_files = 2000
    scanned = 0
    files = list(iter_source_files(root, ctx.settings.index_exclude_dirs, max_files=max_files))
    for p in files:
        try:
            size = p.stat().st_size
        except OSError:
            continue
        if size > _MAX_GREP_BYTES:
            continue
        if scanned + size > _TOTAL_GREP_BYTES:
            hits.append(f"... [已扫描 {scanned} 字节，达到上限；请用更精确的 pattern]")
            break
        scanned += size
        rel = p.relative_to(root).as_posix()
        try:
            with p.open("r", encoding="utf-8", errors="replace") as fh:
                for i, line in enumerate(fh, start=1):
                    line = line.rstrip("\r\n")
                    try:
                        hit = rx.search(line, timeout=0.2) if mod is not re else rx.search(line)
                    except TimeoutError:
                        _warn(ctx, f"grep 在 {rel}:{i} 上超时，已跳过该行")
                        continue
                    if not hit:
                        continue
                    hits.append(f"{rel}:{i}: {line.strip()[:140]}")
                    if len(hits) >= 40:
                        return "\n".join(hits) + "\n... (命中过多，请缩小 pattern)"
        except OSError as exc:
            _warn(ctx, f"grep 读取失败 {rel}: {exc}")
            continue
    if not hits:
        return f"[no match] {pattern}"
    if len(files) >= max_files:
        return "\n".join(hits) + f"\n... (已扫 {max_files} 个文件，请用更精确的 pattern)"
    return "\n".join(hits)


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
    try:
        depth = max(1, min(int(depth), 3))
    except (TypeError, ValueError):
        return "[error] depth 必须是整数"
    sid = rows[0]["id"]
    out = [ctx.graph.ego_summary(sid)]
    if depth > 1:
        weights = ctx.graph.expand([sid], depth=depth, max_nodes=40)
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
    try:
        n = max(1, min(int(n), 50))
    except (TypeError, ValueError):
        return "[error] n 必须是整数"
    args = ["log", f"-{n}", "--pretty=format:%h %ad %s", "--date=short"]
    if path:
        try:
            resolve_under(_root(ctx), path)
        except ValueError as exc:
            return f"[error] {exc}"
        args += ["--", path]
    try:
        p = _git(_root(ctx), *args)
    except subprocess.TimeoutExpired:
        return "[error] git log 超时"
    return p.stdout.strip() or p.stderr.strip()[:400] or "(无提交历史)"


def _artifact_rel(ctx: ToolContext, root: Path, name: str) -> str:
    """把 coverage/编译器产物里的路径映射回逻辑仓库根相对路径。

    子进程沙箱给的是宿主绝对路径；Docker 给的是 `/work` 前缀的容器路径。
    `--repo` 指向子目录时，容器前缀是 `/work/<subdir>`，这里统一裁掉。
    """
    raw = name.replace("\\", "/")
    worktree = Path(getattr(ctx.sandbox, "worktree", root)).resolve()
    try:
        sub = root.resolve().relative_to(worktree).as_posix()
    except ValueError:
        sub = "."
    prefix = "/work" if sub == "." else f"/work/{sub}"
    if raw == prefix:
        return "."
    if raw.startswith(prefix + "/"):
        raw = raw[len(prefix) + 1:]
    try:
        return Path(raw).resolve().relative_to(root.resolve()).as_posix()
    except (OSError, ValueError):
        return raw


def _restore_test_baseline(ctx: ToolContext) -> None:
    """执行测试前把工作区里的测试文件恢复为 HEAD 基线版本。"""
    restore = getattr(ctx.sandbox, "restore_test_baseline", None)
    if not callable(restore):
        return
    restored = restore()
    if restored:
        _warn(ctx, "执行测试前已恢复基线测试文件: " + ", ".join(restored[:6]))


def sbfl_rank(ctx: ToolContext, test_target: str | None = None) -> str:
    """频谱定位（简化版 Ochiai）。

    有 coverage 时：跑失败测试并采集执行行，把"只在失败测试里被执行到"的行排前面。
    没有 coverage 时：解析 traceback 里的 File/line 帧，按出现次数排序。
    coverage 采集依赖 Python 运行时，非 Python 仓库直接给出定位建议。
    """
    if ctx.sandbox is None:
        return "[error] 无沙箱"
    root = _root(ctx)
    try:
        project = resolve_test_command(ctx, test_target)
    except ValueError as exc:
        return f"[error] {exc}"
    if project.runner != "pytest":
        return (f"[sbfl] 该仓库的测试 runner 是 {project.runner or '未知'}，"
                "频谱定位依赖 Python coverage。请用 execute_test 的失败输出与 grep_symbol 定位。")
    _restore_test_baseline(ctx)
    # 命令模板里的完整命令不当作 pytest 目标；此时跑全量测试采集覆盖率。
    target = "" if looks_like_command(test_target or "") else _target(ctx, test_target)
    data_arg = ctx.sandbox.exec_path("coverage.data")
    json_arg = ctx.sandbox.exec_path("coverage.json")
    json_host = ctx.sandbox.host_artifact("coverage.json")
    cmd = _py(ctx, "coverage", "run", f"--data-file={data_arg}", "-m", "pytest",
              *PYTEST_ISOLATION)
    if target and target not in (".", "./"):
        cmd += ["--", target]
    res = ctx.sandbox.run(cmd, timeout=ctx.settings.sandbox_timeout_s)
    cov_json: dict = {}
    if res.code in (0, 1):
        c2 = ctx.sandbox.run(_py(ctx, "coverage", "json", f"--data-file={data_arg}",
                                 "-o", json_arg, "-q"), timeout=120)
        if c2.code == 0 and json_host.exists():
            try:
                cov_json = json.loads(json_host.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                _warn(ctx, f"SBFL：coverage JSON 读取失败 {exc}")
                cov_json = {}
    if res.code in (0, 1) and not cov_json:
        _warn(ctx, "SBFL：coverage 数据不可用（模块缺失或 --data-file 不兼容），回退到 traceback 帧定位")

    frames: dict[tuple[str, int], int] = {}
    for m in TRACEBACK_FRAME.finditer((res.err or "") + (res.out or "")):
        key = (_artifact_rel(ctx, root, m.group(1)), int(m.group(2)))
        frames[key] = frames.get(key, 0) + 1

    lines: list[tuple[str, int, float, str]] = []
    for fname, info in (cov_json.get("files") or {}).items():
        rel = _artifact_rel(ctx, root, fname)
        executed = set(info.get("executed_lines") or [])
        for (f, ln), cnt in frames.items():
            if ln in executed and f == rel:
                lines.append((rel, ln, 2.0 + cnt, "traceback 帧 + 被执行"))
        if any(f == rel for f, _ in frames):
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
    chunk_cache: dict[str, list] = {}
    out = ["[sbfl] 可疑位置（分高优先）:"]
    for rel, ln, score, why in ranked:
        if rel not in chunk_cache:
            chunk_cache[rel] = ctx.store.chunks_by_file(rel)
        sym = ""
        for r in chunk_cache[rel]:
            if r["start"] <= ln <= r["end"]:
                sym = ctx.store.symbol_labels([r["symbol_id"]]).get(r["symbol_id"], "")
                break
        out.append(f"  {score:5.2f}  {rel}:{ln}  {sym}   ({why})")
    return "\n".join(out)


# ---------------------------------------------------------------- 写
def patch_paths(patch: str) -> list[str]:
    """补丁涉及的路径，保持出现顺序并跳过 /dev/null。"""
    paths: list[str] = []
    for line in patch.splitlines():
        m = _DIFF_PATH.match(line)
        if m:
            paths.append(m.group(1))
        m = _DIFF_GIT.match(line)
        if m:
            paths.extend(m.groups())
        m = _RENAME.match(line)
        if m:
            paths.append(m.group(1).strip())
    return [raw for raw in paths if raw != "/dev/null"]


def _validate_patch_paths(patch: str) -> str | None:
    """返回错误信息；None 表示路径全部合法。"""
    for raw in patch_paths(patch):
        if raw == "/dev/null":
            continue
        if raw.startswith('"') or raw.startswith("'"):
            return f"补丁路径不支持引号形式: {raw}"
        name = raw
        if name.startswith("a/") or name.startswith("b/"):
            name = name[2:]
        p = Path(name)
        if p.is_absolute() or ".." in p.parts:
            return f"补丁包含越界路径: {raw}"
        if is_internal_rel(p) or p.name in INTERNAL_FILES:
            return f"补丁试图修改内部路径: {raw}"
        if "\x00" in name:
            return "补丁路径包含空字节"
        blocked = _protected_path(name)
        if blocked:
            return blocked
    return None


_HUNK_HEAD = re.compile(r"^@@ -(\d+)(?:,\d+)? \+\d+(?:,\d+)? @@")
_NEW_PATH = re.compile(r"^\+\+\+\s+(\S+)")


def _split_patch_sections(lines: list[str]) -> list[list[str]]:
    """按文件切分 unified diff；hunk 内的 `---` 开头内容不会被误判为文件头。"""
    sections: list[list[str]] = []
    current: list[str] = []
    in_hunk = False
    old_left = new_left = 0
    for line in lines:
        if in_hunk:
            current.append(line)
            if line.startswith((" ", "-")):
                old_left -= 1
            if line.startswith((" ", "+")):
                new_left -= 1
            if old_left <= 0 and new_left <= 0:
                in_hunk = False
            continue
        if _HUNK_HEAD.match(line):
            in_hunk = True
            current.append(line)
            continue
        new_file = line.startswith("diff --git ") or (
            line.startswith("--- ") and any(x.startswith("+++ ") for x in current))
        if new_file and current:
            sections.append(current)
            current = []
        current.append(line)
    if current:
        sections.append(current)
    return sections


def _section_target(section: list[str]) -> str | None:
    for line in section:
        m = _NEW_PATH.match(line)
        if not m:
            continue
        raw = m.group(1)
        if raw == "/dev/null":
            return None
        if raw.startswith(("a/", "b/")):
            raw = raw[2:]
        return raw
    return None


def _read_preimage(path: Path) -> list[str] | None:
    """目标文件的现有行，用于补齐 hunk 的尾部上下文；读不了时返回 None。"""
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return None
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return lines


def _pad_hunk_tail(body: list[str], old_start: int, pre: list[str]) -> list[str]:
    """hunk 以增删行结尾时补一行真实上下文。

    `git apply` 默认要求 hunk 至少带一行尾部上下文，否则报 "patch does not apply"
    （模型生成的 diff 常把补丁截在修改行上）。补齐后仍走严格匹配，定位偏移不会被放宽。
    """
    real = [line for line in body if not line.startswith("\\")]
    if not real or real[-1].startswith(" "):
        return []
    if body and body[-1].startswith("\\"):
        return []
    old_len = sum(1 for line in real if line.startswith((" ", "-")))
    idx = old_start + old_len - 1
    if idx < 0 or idx >= len(pre):
        return []
    return [" " + pre[idx] + "\n"]


def _pad_patch_context(patch: str, root: Path) -> str:
    """逐文件补齐 hunk 尾部上下文；只处理文本补丁，二进制片段保持原样。"""
    out: list[str] = []
    for section in _split_patch_sections(patch.splitlines(keepends=True)):
        if any("GIT binary patch" in line for line in section):
            out.extend(section)
            continue
        target = _section_target(section)
        pre = _read_preimage(root / target) if target else None
        if pre is None:
            out.extend(section)
            continue
        i = 0
        while i < len(section):
            line = section[i]
            m = _HUNK_HEAD.match(line)
            if not m:
                out.append(line)
                i += 1
                continue
            j = i + 1
            while j < len(section) and not _HUNK_HEAD.match(section[j]):
                j += 1
            body = section[i + 1:j]
            out.append(line)
            out.extend(body)
            out.extend(_pad_hunk_tail(body, int(m.group(1)), pre))
            i = j
    return "".join(out)


def apply_patch(ctx: ToolContext, patch: str) -> str:
    patch = normalize_patch(patch)
    if not patch or "---" not in patch or "@@" not in patch:
        return "[error] patch 不是 unified diff（需要 ---/+++/@@ 头）"
    if len(patch.encode("utf-8")) > ctx.settings.max_patch_bytes:
        return f"[error] 补丁超过 {ctx.settings.max_patch_bytes} 字节，视为失控，请拆小"
    bad = _validate_patch_paths(patch)
    if bad:
        return f"{APPLY_FAILED} {bad}"
    try:
        root = _write_root(ctx)
    except ValueError as exc:
        return f"{APPLY_FAILED} {exc}"
    patch = _pad_patch_context(patch, root)
    tmp = ctx.sandbox.host_artifact("repopilot.patch")
    before = _protected_worktree_state(root)
    try:
        tmp.write_bytes(patch.encode("utf-8"))
        # 模型生成的 hunk 头行数经常与实际行数差一两行；--recount 按正文重算。
        check = _git(root, "apply", "--recount", "--check", str(tmp), timeout=30)
        if check.returncode != 0:
            return f"{APPLY_FAILED} git apply --check\n{check.stderr[:800]}"
        real = _git(root, "apply", "--recount", str(tmp), timeout=30)
        if real.returncode != 0:
            return f"{APPLY_FAILED}\n{real.stderr[:800]}"
        after = _protected_worktree_state(root)
        if after != before:
            # 头解析与实际落盘结果不一致时回滚本次补丁，验证基线保持基线版本。
            _git(root, "apply", "-R", "--recount", str(tmp), timeout=30)
            touched = sorted(k for k in set(before) | set(after)
                             if before.get(k) != after.get(k))
            return f"{APPLY_FAILED} 补丁落盘触及受保护路径，已回滚: {', '.join(touched)[:200]}"
    except subprocess.TimeoutExpired:
        return f"{APPLY_FAILED} git apply 超时"
    except OSError as exc:
        return f"{APPLY_FAILED} 无法写入临时补丁: {exc}"
    finally:
        tmp.unlink(missing_ok=True)
    note = getattr(ctx.sandbox, "note_writes", None)
    if note is not None:
        note(patch_paths(patch))
    return f"{APPLIED} 补丁已写入 {root}（共 {len(patch.splitlines())} 行）"


def create_file(ctx: ToolContext, path: str, content: str) -> str:
    try:
        p = _safe_path(ctx, path, writable=True)
    except ValueError as exc:
        return f"[error] {exc}"
    blocked = _protected_path(path)
    if blocked:
        return f"{APPLY_FAILED} {blocked}"
    if p.exists():
        return f"[error] 文件已存在: {path}（请用 apply_patch）"
    if len(content.encode("utf-8")) > 200_000:
        return "[error] 文件内容超过 200KB，请拆分为补丁"
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    except OSError as exc:
        return f"[error] 写入失败: {exc}"
    note = getattr(ctx.sandbox, "note_writes", None)
    if note is not None:
        note([path])
    return f"[created] {path} ({len(content.splitlines())} 行)"


# ---------------------------------------------------------------- 执行
def _target(ctx: ToolContext, target: str | None) -> str:
    """测试目标的统一清洗。

    pytest 接受文件路径与 `::node`，Maven/Gradle 接受类名与 `Class#method`，
    Go 接受包路径。目标只允许仓库内相对路径或标识符；绝对路径与 `..` 直接拒绝。
    """
    return clean_target(target)


def _run_command(ctx: ToolContext, tc: TestCommand) -> RunResult:
    res = ctx.sandbox.run(list(tc.argv), timeout=ctx.settings.sandbox_timeout_s,
                          cwd=tc.cwd)
    res.command = tc.describe()
    res.runner = tc.runner
    res.kind = classify(res, tc.runner)
    return res


def _run_spec(ctx: ToolContext, spec: str | None) -> RunResult:
    try:
        tc = resolve_test_command(ctx, spec)
    except UnsupportedRepo as exc:
        return RunResult(2, "", str(exc), kind="unavailable")
    except ValueError as exc:
        return RunResult(2, "", str(exc), kind="invalid")
    return _run_command(ctx, tc)


def _plan_command(plan: dict) -> TestCommand | None:
    """把基线阶段解析好的测试命令还原成 TestCommand。"""
    argv = tuple(str(x) for x in (plan.get("argv") or ()) if x)
    if not argv:
        return None
    return TestCommand(argv, str(plan.get("cwd") or "."), str(plan.get("runner") or ""),
                       str(plan.get("lang") or ""), str(plan.get("base") or "."))


def execute_test(ctx: ToolContext, target: str | None = None,
                 plan: dict | None = None) -> RunResult:
    """结构化的测试执行结果。verify 节点用 `judge()` 判定，绝不解析字符串。

    `plan` 是基线阶段（locate，任何写操作之前）解析好的测试命令；
    带上它后，验证调用哪条命令由基线仓库决定，与工作区的后续改动无关。
    """
    if ctx.sandbox is None:
        return RunResult(2, "", "无沙箱", kind="unavailable")
    _restore_test_baseline(ctx)
    if plan:
        tc = _plan_command(plan)
        if tc is None:
            return RunResult(2, "", "基线测试命令为空", kind="unavailable")
        return _run_command(ctx, tc)
    try:
        spec = _target(ctx, target)
    except ValueError as exc:
        return RunResult(2, "", str(exc), kind="invalid")
    return _run_spec(ctx, spec)


def _lint_with_label(ctx: ToolContext) -> tuple[RunResult, str]:
    """编译/静态检查：按构建系统选择编译命令，Python 仓库用 ruff + compileall。"""
    if ctx.sandbox is None:
        return RunResult(2, "", "无沙箱", kind="unavailable"), "none"
    try:
        tc = resolve_lint_command(ctx)
    except ValueError as exc:
        return RunResult(2, "", str(exc), kind="unavailable"), "none"
    if tc is not None:
        res = ctx.sandbox.run(list(tc.argv), timeout=ctx.settings.sandbox_timeout_s,
                              cwd=tc.cwd)
        res.command = tc.describe()
        res.runner = tc.runner
        res.kind = "passed" if res.ok else "lint_failed"
        return res, tc.runner
    res = ctx.sandbox.run(_py(ctx, "ruff", "check", "."), timeout=60)
    if res.code in (0, 1) and "No module named" not in (res.err or ""):
        res.kind = "passed" if res.ok else "lint_failed"
        return res, "ruff"
    fallback = ctx.sandbox.run(_py(ctx, "compileall", "-q", "."), timeout=90)
    fallback.kind = "passed" if fallback.ok else "lint_failed"
    return fallback, "compileall 兜底"


def execute_lint(ctx: ToolContext) -> RunResult:
    """结构化的编译/静态检查结果：有构建系统时执行编译，否则 ruff 或 compileall。"""
    res, _label = _lint_with_label(ctx)
    return res


def run_test(ctx: ToolContext, target: str | None = None) -> str:
    """工具版：返回给 LLM 的文本。结构化结果由 verify 节点直接用 execute_test。"""
    res = execute_test(ctx, target)
    return res.summary()


def run_lint(ctx: ToolContext) -> str:
    res, label = _lint_with_label(ctx)
    return f"[lint: {label}]\n" + res.summary(2000)
