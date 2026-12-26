"""沙箱：所有写操作与命令执行都在这里，Agent 永远不碰用户工作区。

两种实现，同一个协议：
- `DockerSandbox`：无网络 + 只读根文件系统 + CPU/内存/时间三限（生产路径）
- `WorktreeSandbox`：git worktree + 子进程（仅在显式允许时使用，自动模式不会降级到这里）

不变式：Agent 改的是 worktree，不是 repo。因此任何一轮失败都可以一键 reset，
产物永远是 `diff()` 出来的补丁，而不是"已经改乱的目录"。

审计修复点：
1. 子进程环境使用白名单，宿主机的 API Key、数据库密码不会传给子进程。
2. 超时按进程树终止。旧实现只杀直接子进程，pytest 派生的进程会继续跑。
3. `diff` 只登记写工具报告过的路径，补丁包含 Agent 新建的文件；
   测试与构建在 worktree 里留下的 `.gradle`、`build`、`target` 等产物不进入补丁。
4. 复用 worktree 前校验归属标记，避免 run_id 撞车时读到别人的工作区。
5. Docker 容器加 `--cap-drop=ALL --read-only --init`，只挂载 worktree 与本次运行的临时目录，
   `cwd` 映射进容器，临时产物按 run 隔离。
"""
from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from ..config import Settings
from ..logging import get_logger
from ..pathutil import resolve_under
from ..verification import is_test_baseline

log = get_logger("repopilot.sandbox")

# 只传递运行 Python、git 与系统调用必需的环境变量。密钥类变量一律不进入子进程。
_ENV_ALLOW = frozenset({
    "PATH", "HOME", "USERPROFILE", "SYSTEMROOT", "SYSTEMDRIVE", "WINDIR",
    "TEMP", "TMP", "TMPDIR", "LANG", "LC_ALL", "LC_CTYPE", "PYTHONIOENCODING",
    "PYTHONUTF8", "PYTHONHASHSEED", "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE",
    "COMSPEC", "PATHEXT", "VIRTUAL_ENV", "CONDA_PREFIX",
    # Windows 上 Python 启动器、pip、node 与编译工具需要这些目录：
    "APPDATA", "LOCALAPPDATA", "PROGRAMDATA", "HOMEDRIVE", "HOMEPATH",
    "PROGRAMFILES", "PROGRAMFILES(X86)", "COMMONPROGRAMFILES",
    "USERNAME", "USERDOMAIN", "TZ",
})


def _safe_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k in _ENV_ALLOW}
    if "HOME" not in env and env.get("USERPROFILE"):
        env["HOME"] = env["USERPROFILE"]
    if extra:
        env.update(extra)
    return env


def _clean_rel(raw: str) -> str | None:
    """把补丁里的路径统一成仓库相对路径；越界与 /dev/null 返回 None。"""
    name = str(raw or "").strip().replace("\\", "/")
    if name.startswith(("a/", "b/")):
        name = name[2:]
    if not name or name == "/dev/null":
        return None
    path = Path(name)
    if path.is_absolute() or ".." in path.parts:
        return None
    return path.as_posix()


@dataclass(slots=True)
class RunResult:
    code: int
    out: str
    err: str
    duration_s: float = 0.0
    timed_out: bool = False
    kind: str = "unknown"     # passed | failed | error | no_tests | timeout | unavailable
    command: str = ""         # 实际执行的命令，便于日志与复盘
    runner: str = ""          # pytest | maven | gradle | go | ctest | make | custom

    @property
    def ok(self) -> bool:
        return self.code == 0 and not self.timed_out

    def summary(self, max_chars: int = 3000) -> str:
        body = (self.out or "") + ("\n[stderr]\n" + self.err if self.err else "")
        if self.timed_out:
            body = f"[TIMEOUT after {self.duration_s:.1f}s]\n" + body
        if len(body) > max_chars:
            body = body[: max_chars // 2] + "\n... [truncated] ...\n" + body[-max_chars // 2:]
        head = f"kind={self.kind}\nexit={self.code}"
        if self.runner:
            head += f"\nrunner={self.runner}"
        if self.command:
            head += f"\ncommand={self.command}"
        return f"{head}\n{body}"


class Sandbox(Protocol):
    worktree: Path
    kind: str

    def setup(self) -> Path: ...
    def run(self, cmd: list[str], timeout: int | None = None, cwd: str | None = None) -> RunResult: ...
    def diff(self) -> str: ...
    def reset(self) -> None: ...
    def restore_test_baseline(self) -> list[str]: ...
    def cleanup(self) -> None: ...
    def exec_path(self, name: str) -> str: ...
    def host_artifact(self, name: str) -> Path: ...


def _kill_tree(proc: subprocess.Popen) -> None:
    """终止整个进程树。子进程再派生的 pytest worker 也一并结束。"""
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                           capture_output=True, timeout=10)
        else:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except Exception:  # noqa: BLE001 - 进程已经退出时忽略
        try:
            proc.kill()
        except Exception:  # noqa: BLE001
            pass


_WIN_EXTS = (".cmd", ".bat", ".exe")


def _resolve_exe(args: list[str], cwd: str | None = None,
                 search_cwd: bool = True) -> list[str]:
    """把裸命令名解析成可执行文件路径。

    Windows 的 `mvn` 实际是 `mvn.cmd`，`gradle` 是 `gradle.bat`；CreateProcess
    不会按 PATHEXT 补全，直接传裸名会得到 WinError 2。CreateProcess 查找可执行
    文件时也不看子进程的 cwd，所以仓库内的 wrapper（mvnw、gradlew）必须按 cwd
    显式解析成绝对路径。扩展名优先于无扩展名文件：git 检出的 `mvnw` 是 POSIX
    shell 脚本，Windows 不能直接执行。

    POSIX 上由 execvp 按 PATH 查找，相对路径（./mvnw）由子进程 chdir 后解析，
    这里保持原样。

    `search_cwd=False` 供 Docker 启动命令使用：宿主机的 `docker` 只按 PATH 解析，
    仓库根目录里的同名文件不会劫持容器启动。容器内 argv 原样传入。
    """
    if not args:
        return args
    first = args[0]
    if os.sep in first or "/" in first or (os.altsep and os.altsep in first):
        return args
    if search_cwd and os.name == "nt" and cwd:
        base = Path(cwd)
        for name in (*(first + ext for ext in _WIN_EXTS), first):
            candidate = base / name
            if candidate.is_file():
                return [str(candidate), *args[1:]]
    found = shutil.which(first)
    if not found:
        return args
    return [found, *args[1:]]


def _run_killable(args: list[str], cwd: str, env: dict[str, str], timeout: float,
                  search_cwd: bool = True) -> RunResult:
    args = _resolve_exe(args, cwd, search_cwd)
    t0 = time.time()
    kwargs: dict = {}
    if os.name == "nt":
        kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        kwargs["start_new_session"] = True
    try:
        proc = subprocess.Popen(args, cwd=cwd, env=env, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, text=True, encoding="utf-8",
                                errors="replace", **kwargs)
    except FileNotFoundError as exc:
        return RunResult(127, "", str(exc), time.time() - t0, kind="unavailable")
    try:
        out, err = proc.communicate(timeout=max(1.0, timeout))
        return RunResult(proc.returncode or 0, out or "", err or "", time.time() - t0)
    except subprocess.TimeoutExpired:
        _kill_tree(proc)
        try:
            out, err = proc.communicate(timeout=5)
        except Exception:  # noqa: BLE001
            out, err = "", ""
        return RunResult(-9, out or "", (err or "") + "\n[进程树已终止]",
                         time.time() - t0, timed_out=True, kind="timeout")


def _git(repo: Path, *args: str, timeout: float = 60.0) -> tuple[int, str, str]:
    git = shutil.which("git") or "git"
    args = (git, "-c", "core.quotepath=false", *args)
    try:
        p = subprocess.run(list(args), cwd=str(repo), capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=timeout,
                           env=_safe_env())
        return p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired:
        return 124, "", f"git 超时: {' '.join(args[1:])}"
    except OSError as exc:
        return 127, "", str(exc)


class WorktreeSandbox:
    """git worktree + 子进程。适合本机开发与 CI-less 环境。"""

    kind = "subprocess"

    def __init__(self, settings: Settings, run_id: str | None = None) -> None:
        self.s = settings
        self.run_id = run_id or uuid.uuid4().hex[:8]
        self.root = settings.data_dir / "worktrees" / self.run_id
        self.worktree = self.root
        self._tmp = settings.tmp_dir / self.run_id
        self._marker = settings.data_dir / "worktrees" / f"{self.run_id}.owner"
        self._touched_file = settings.data_dir / "worktrees" / f"{self.run_id}.touched.json"
        self._touched: set[str] = self._load_touched()

    # ---------------- 写路径记录 ----------------
    def _load_touched(self) -> set[str]:
        """恢复本次运行写工具报告过的路径，进程重启后补丁仍只含 Agent 改动。"""
        try:
            data = json.loads(self._touched_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return set()
        return {str(item) for item in data if isinstance(item, str)}

    def note_writes(self, paths) -> None:
        """登记写工具落盘的仓库相对路径。

        补丁以这些路径为准生成：Agent 新建的源文件进入补丁，测试与构建
        在 worktree 里产生的缓存目录不进入补丁。
        """
        changed = False
        for raw in paths:
            rel = _clean_rel(raw)
            if rel is None or rel in self._touched:
                continue
            self._touched.add(rel)
            changed = True
        if changed:
            self._save_touched()

    def _save_touched(self) -> None:
        try:
            self._touched_file.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._touched_file.with_suffix(".tmp")
            tmp.write_text(json.dumps(sorted(self._touched), ensure_ascii=False),
                           encoding="utf-8")
            tmp.replace(self._touched_file)
        except OSError as exc:
            log.warning("记录写路径失败: %s", exc)

    def restore_test_baseline(self) -> list[str]:
        """把工作区的测试文件恢复为 HEAD 基线版本，并移除工作区新增的测试文件。

        返回被恢复的仓库相对路径。执行测试前调用，判定基准由此始终来自基线提交；
        恢复动作同时从写路径登记里移除对应条目，补丁只保留源码改动。
        """
        if not self.repo_dir.exists():
            return []
        restored: list[str] = []
        code, out, _ = _git(self.repo_dir, "diff", "--name-only", "-z", "--relative",
                            "--no-renames", "HEAD", "--", ".")
        if code == 0:
            changed = sorted({rel for rel in out.split("\0")
                              if rel and is_test_baseline(rel)})
            if changed:
                back, _, err = _git(self.repo_dir, "checkout", "HEAD", "--", *changed)
                if back == 0:
                    restored.extend(changed)
                else:
                    log.warning("恢复基线测试文件失败: %s", err.strip()[:200])
        code, out, _ = _git(self.repo_dir, "ls-files", "--others", "--exclude-standard",
                            "-z", "--", ".")
        if code == 0:
            for rel in (p for p in out.split("\0") if p and is_test_baseline(p)):
                try:
                    resolve_under(self.repo_dir, rel).unlink(missing_ok=True)
                    restored.append(rel)
                except (OSError, ValueError) as exc:
                    log.warning("移除新增测试文件失败 %s: %s", rel, exc)
        if restored:
            kept = self._touched.intersection(restored)
            if kept:
                self._touched.difference_update(kept)
                self._save_touched()
        return restored

    # ---------------- 路径 ----------------
    @property
    def repo_dir(self) -> Path:
        """工具与索引使用的逻辑仓库根。

        worktree 建在 git 顶层目录上；`--repo` 指向子目录时，工具相对子目录解析路径，
        与索引使用同一套基准。`repo_subdir` 由 Settings 在加载时统一计算。
        """
        sub = getattr(self.s, "repo_subdir", ".") or "."
        return self.root if sub in ("", ".") else self.root / sub

    @property
    def _git_repo(self) -> Path:
        return getattr(self.s, "git_root", None) or self.s.repo_root

    def _resolve_cwd(self, cwd: str | None) -> Path:
        if cwd is None:
            return self.repo_dir
        raw = Path(cwd)
        if raw.is_absolute():
            try:
                rel = raw.resolve().relative_to(self.worktree.resolve())
            except ValueError as exc:
                raise ValueError(f"cwd 必须位于 worktree 内: {cwd}") from exc
        else:
            rel = raw
        try:
            target = resolve_under(self.worktree, rel)
        except ValueError as exc:
            raise ValueError(f"cwd 非法: {cwd}") from exc
        return target if target.exists() else self.repo_dir

    def exec_path(self, name: str) -> str:
        """命令参数里使用的临时文件路径。子进程沙箱直接返回宿主路径。"""
        self._tmp.mkdir(parents=True, exist_ok=True)
        return str(self._tmp / name)

    def host_artifact(self, name: str) -> Path:
        self._tmp.mkdir(parents=True, exist_ok=True)
        return self._tmp / name

    # ---------------- 生命周期 ----------------
    def _owned(self) -> bool:
        try:
            owner = self._marker.read_text(encoding="utf-8").strip()
        except OSError:
            return False
        if owner != str(self._git_repo.resolve()):
            return False
        if not (self.root / ".git").exists():
            return False
        code, out, _ = _git(self.root, "rev-parse", "--show-toplevel")
        return code == 0 and Path(out.strip()).resolve() == self.root.resolve()

    def setup(self) -> Path:
        self.root.parent.mkdir(parents=True, exist_ok=True)
        self._tmp.mkdir(parents=True, exist_ok=True)
        if self.root.exists():
            if self._owned():
                # 已存在且归属正确：恢复运行，绝不能 reset，否则会抹掉上一轮的改动
                return self.worktree
            log.warning("worktree 归属校验失败，清理后重建: %s", self.root)
            _git(self._git_repo, "worktree", "remove", "--force", str(self.root))
            shutil.rmtree(self.root, ignore_errors=True)
        code, _out, err = _git(self._git_repo, "rev-parse", "--show-toplevel")
        if code != 0:
            raise RuntimeError(f"repo 不是 git 仓库，无法创建 worktree: {err.strip()[:200]}")
        code, _, err = _git(self._git_repo, "worktree", "add", "--detach", str(self.root), "HEAD")
        if code != 0:
            shutil.rmtree(self.root, ignore_errors=True)
            raise RuntimeError(f"git worktree add 失败: {err.strip()[:200]}")
        self._marker.write_text(str(self._git_repo.resolve()), encoding="utf-8")
        return self.worktree

    def run(self, cmd: list[str], timeout: int | None = None, cwd: str | None = None) -> RunResult:
        if not cmd or not all(isinstance(x, str) and x for x in cmd):
            return RunResult(2, "", "命令必须是非空字符串列表")
        timeout = self.s.sandbox_timeout_s if timeout is None else max(1, int(timeout))
        python_path = str(self.repo_dir)
        if self.repo_dir.resolve() != self.worktree.resolve():
            python_path += os.pathsep + str(self.worktree)
        env = _safe_env({
            "PYTHONPATH": python_path,
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONPYCACHEPREFIX": str(self._tmp / "pycache"),
            "TMPDIR": str(self._tmp),
            "REPOPILOT_TMP": str(self._tmp),
        })
        try:
            workdir = self._resolve_cwd(cwd)
        except ValueError as exc:
            return RunResult(2, "", str(exc))
        return _run_killable(cmd, str(workdir), env, timeout)

    def diff(self) -> str:
        """返回逻辑仓库根下的 unified diff，路径与索引基准一致。

        只把写工具报告过的新文件登记为 intent-to-add，`git diff HEAD --relative`
        才会输出"新文件"片段；测试与构建产生的 `.gradle`、`build`、`target`
        等未跟踪产物不进入补丁。`--repo` 指向子目录时路径裁到逻辑仓库根，
        模型与索引看到的是同一套路径。
        """
        if not self.repo_dir.exists():
            return ""
        new_files = [p for p in sorted(self._touched)
                     if (self.repo_dir / p).is_file()]
        if new_files:
            # -f：写工具明确创建的路径即使命中 .gitignore 也进入补丁；
            # 未登记的构建产物不在参数里，因此不会出现。
            code, _, err = _git(self.repo_dir, "add", "-f", "-N", "--", *new_files)
            if code != 0:
                log.warning("git add -N 失败: %s", err.strip()[:200])
        code, out, err = _git(self.repo_dir, "diff", "HEAD", "--relative", "--binary", "--", ".")
        if code != 0:
            log.warning("git diff 失败: %s", err.strip()[:200])
            return ""
        return out

    def untracked(self) -> list[str]:
        if not self.repo_dir.exists():
            return []
        code, out, _ = _git(self.repo_dir, "ls-files", "-o", "--exclude-standard", "--", ".")
        return [ln for ln in out.splitlines() if ln.strip()] if code == 0 else []

    def reset(self) -> None:
        if not self.repo_dir.exists():
            return
        _git(self.repo_dir, "reset", "--hard", "HEAD")
        _git(self.repo_dir, "clean", "-fd")
        self._touched.clear()
        self._touched_file.unlink(missing_ok=True)

    def cleanup(self) -> None:
        self._marker.unlink(missing_ok=True)
        self._touched_file.unlink(missing_ok=True)
        if self.root.exists():
            _git(self._git_repo, "worktree", "remove", "--force", str(self.root))
            shutil.rmtree(self.root, ignore_errors=True)
        shutil.rmtree(self._tmp, ignore_errors=True)


_DOCKER_OK: bool | None = None
_DOCKER_CHECKED_AT = 0.0
_DOCKER_TTL_S = 30.0


def docker_daemon_ok() -> bool:
    """CLI 存在不等于 daemon 在跑。结果缓存 30 秒，避免每次执行都探测。"""
    global _DOCKER_OK, _DOCKER_CHECKED_AT
    now = time.time()
    if _DOCKER_OK is not None and now - _DOCKER_CHECKED_AT < _DOCKER_TTL_S:
        return _DOCKER_OK
    if shutil.which("docker") is None:
        _DOCKER_OK, _DOCKER_CHECKED_AT = False, now
        return False
    try:
        p = subprocess.run(["docker", "info", "--format", "{{.ServerVersion}}"],
                           capture_output=True, text=True, timeout=6, env=_safe_env())
        _DOCKER_OK = p.returncode == 0 and bool(p.stdout.strip())
    except Exception:  # noqa: BLE001
        _DOCKER_OK = False
    _DOCKER_CHECKED_AT = now
    return _DOCKER_OK


def _container_repo_path(sandbox: WorktreeSandbox) -> str:
    rel = sandbox.repo_dir.resolve().relative_to(sandbox.worktree.resolve()).as_posix()
    return "/work" if rel == "." else f"/work/{rel}"


class DockerSandbox(WorktreeSandbox):
    """容器内执行：无网络、只读根文件系统、能力清零、CPU/内存/时间三限。

    镜像里没有项目依赖时，`python -m pytest` 会 import 失败。请把
    `REPOPILOT_SANDBOX_IMAGE` 换成项目自己的 CI 镜像。
    """

    kind = "docker"
    CONTAINER_TMP = "/tmp/repopilot"

    def __init__(self, settings: Settings, run_id: str | None = None) -> None:
        super().__init__(settings, run_id)
        self._containers: list[str] = []

    def available(self) -> bool:
        return docker_daemon_ok()

    def exec_path(self, name: str) -> str:
        self._tmp.mkdir(parents=True, exist_ok=True)
        return f"{self.CONTAINER_TMP}/{name}"

    def _container_cwd(self, cwd: str | None) -> str:
        workdir = self._resolve_cwd(cwd)
        rel = workdir.resolve().relative_to(self.worktree.resolve()).as_posix()
        return "/work" if rel == "." else f"/work/{rel}"

    def _user_args(self) -> list[str]:
        user = self.s.sandbox_user
        if not user and os.name != "nt":
            user = f"{os.getuid()}:{os.getgid()}"
        return ["--user", user] if user else []

    def run(self, cmd: list[str], timeout: int | None = None, cwd: str | None = None) -> RunResult:
        if not cmd or not all(isinstance(x, str) and x for x in cmd):
            return RunResult(2, "", "命令必须是非空字符串列表")
        timeout = self.s.sandbox_timeout_s if timeout is None else max(1, int(timeout))
        self._tmp.mkdir(parents=True, exist_ok=True)
        name = f"repopilot-{self.run_id}-{uuid.uuid4().hex[:6]}"
        try:
            workdir = self._container_cwd(cwd)
        except ValueError as exc:
            return RunResult(2, "", str(exc))
        args = [
            "docker", "run", "--rm", "--name", name,
            f"--network={self.s.sandbox_network}",
            f"--cpus={self.s.sandbox_cpus}",
            f"--memory={self.s.sandbox_memory}",
            "--pids-limit=512",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            "--read-only",
            "--init",
            "--tmpfs", "/tmp/run:rw,noexec,nosuid,size=64m",
            *self._user_args(),
            "-v", f"{self.worktree}:/work:rw",
            "-v", f"{self._tmp}:{self.CONTAINER_TMP}:rw",
            "-w", workdir,
            "-e", "PYTHONPATH=" + _container_repo_path(self),
            "-e", "PYTHONDONTWRITEBYTECODE=1",
            "-e", "PYTHONPYCACHEPREFIX=/tmp/pycache",
            "-e", f"TMPDIR={self.CONTAINER_TMP}",
            "-e", f"HOME={self.CONTAINER_TMP}",
            "-e", f"REPOPILOT_TMP={self.CONTAINER_TMP}",
            # JVM 从 passwd 读取 user.home，忽略 HOME；根文件系统只读时
            # Gradle 与 Maven 会尝试写 /root/.gradle 或 /root/.m2 并失败。
            # 这两个变量把构建缓存与本地仓库固定到可写挂载点。
            "-e", f"GRADLE_USER_HOME={self.CONTAINER_TMP}/.gradle",
            "-e", f"MAVEN_OPTS=-Duser.home={self.CONTAINER_TMP} "
                  f"-Dmaven.repo.local={self.CONTAINER_TMP}/.m2/repository",
            self.s.sandbox_image,
            *cmd,
        ]
        self._containers.append(name)
        t0 = time.time()
        res = _run_killable(args, str(self.s.repo_root), _safe_env(), timeout + 20,
                            search_cwd=False)
        if res.timed_out:
            subprocess.run(["docker", "rm", "-f", name], capture_output=True,
                           env=_safe_env(), timeout=15)
            res.err = (res.err or "") + "\ndocker 容器已强制删除"
        return res

    def run_python(self, module: str, *args: str, timeout: int | None = None) -> RunResult:
        return self.run(["python", "-m", module, *args], timeout=timeout)

    def cleanup(self) -> None:
        for name in self._containers:
            subprocess.run(["docker", "rm", "-f", name], capture_output=True,
                           env=_safe_env(), timeout=15)
        self._containers.clear()
        super().cleanup()


def cleanup_stale_worktrees(settings: Settings, max_age_s: float = 86_400.0) -> int:
    """删除超过保留期的 worktree 与临时目录，避免崩溃 run 留下永久副本。

    归属标记文件的修改时间就是 run 结束/最后写入时间；只清理超过 max_age_s 的目录，
    正在运行的 worktree 不受影响。
    """
    base = settings.data_dir / "worktrees"
    if not base.is_dir():
        return 0
    now = time.time()
    removed = 0
    for marker in base.glob("*.owner"):
        try:
            age = now - marker.stat().st_mtime
        except OSError:
            continue
        if age < max_age_s:
            continue
        run_id = marker.stem
        root = base / run_id
        _git(settings.repo_root, "worktree", "remove", "--force", str(root))
        shutil.rmtree(root, ignore_errors=True)
        shutil.rmtree(settings.tmp_dir / run_id, ignore_errors=True)
        (base / f"{run_id}.touched.json").unlink(missing_ok=True)
        marker.unlink(missing_ok=True)
        removed += 1
    if removed:
        _git(settings.repo_root, "worktree", "prune")
    return removed


def get_sandbox(settings: Settings, run_id: str | None = None) -> Sandbox:
    """按配置选择沙箱。

    `subprocess` 沙箱在本机执行仓库代码，没有网络或资源隔离。启用它需要两个条件：
    REPOPILOT_SANDBOX=subprocess，以及 REPOPILOT_ALLOW_UNSAFE_SUBPROCESS=1。
    `auto` 在 Docker daemon 不可用时直接报错，不做静默降级。
    """
    mode = settings.sandbox
    if mode == "docker":
        return DockerSandbox(settings, run_id)
    if mode == "subprocess":
        if not settings.allow_unsafe_subprocess:
            raise RuntimeError(
                "subprocess 沙箱在本机执行仓库代码。确认仓库可信后，"
                "设置 REPOPILOT_ALLOW_UNSAFE_SUBPROCESS=1 再启用；"
                "执行陌生仓库代码请使用 Docker 沙箱。"
            )
        log.warning("使用 subprocess 沙箱：无网络/资源隔离，只应在可信仓库上使用")
        return WorktreeSandbox(settings, run_id)
    docker = DockerSandbox(settings, run_id)
    if docker.available():
        return docker
    raise RuntimeError(
        "Docker daemon 未运行，且未显式允许 subprocess 沙箱。"
        "执行陌生仓库代码前请启动 Docker，或同时设置 "
        "REPOPILOT_SANDBOX=subprocess 与 REPOPILOT_ALLOW_UNSAFE_SUBPROCESS=1。"
    )
