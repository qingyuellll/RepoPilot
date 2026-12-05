"""沙箱：所有写操作与命令执行都在这里，Agent 永远不碰用户工作区。

两种实现，同一个协议：
- `DockerSandbox`：无网络 + 仓库只读挂载 + CPU/内存/时间三限（生产路径）
- `WorktreeSandbox`：git worktree + 子进程（仅在显式允许时使用，自动模式不会降级到这里）

不变式：**Agent 改的是 worktree，不是 repo。** 因此任何一轮失败都可以一键 reset，
产物永远是 `diff()` 出来的补丁，而不是"已经改乱的目录"。
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from ..config import Settings
from ..logging import get_logger

log = get_logger("repopilot.sandbox")


@dataclass(slots=True)
class RunResult:
    code: int
    out: str
    err: str
    duration_s: float = 0.0
    timed_out: bool = False

    @property
    def ok(self) -> bool:
        return self.code == 0 and not self.timed_out

    def summary(self, max_chars: int = 3000) -> str:
        body = (self.out or "") + ("\n[stderr]\n" + self.err if self.err else "")
        if self.timed_out:
            body = f"[TIMEOUT after {self.duration_s:.1f}s]\n" + body
        if len(body) > max_chars:
            body = body[: max_chars // 2] + "\n... [truncated] ...\n" + body[-max_chars // 2:]
        return f"exit={self.code}\n{body}"


class Sandbox(Protocol):
    worktree: Path

    def setup(self) -> Path: ...
    def run(self, cmd: list[str], timeout: int | None = None, cwd: str | None = None) -> RunResult: ...
    def diff(self) -> str: ...
    def reset(self) -> None: ...
    def cleanup(self) -> None: ...


def _git(repo: Path, *args: str) -> tuple[int, str, str]:
    git = shutil.which("git") or "git"
    p = subprocess.run([git, *args], cwd=str(repo), capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    return p.returncode, p.stdout, p.stderr


class WorktreeSandbox:
    """git worktree + 子进程。适合本机开发与 CI-less 环境。"""

    kind = "subprocess"

    def __init__(self, settings: Settings, run_id: str | None = None) -> None:
        self.s = settings
        self.run_id = run_id or uuid.uuid4().hex[:8]
        self.root = settings.data_dir / "worktrees" / self.run_id
        self.worktree = self.root
        self._baseline = ""

    def setup(self) -> Path:
        self.root.parent.mkdir(parents=True, exist_ok=True)
        if self.root.exists():
            # 已存在（恢复运行 / 重试）时绝不能 reset：那会把上一轮 agent 的改动抹掉
            return self.worktree
        code, out, err = _git(self.s.repo_root, "rev-parse", "--show-toplevel")
        if code != 0:
            raise RuntimeError(f"repo 不是 git 仓库，无法创建 worktree: {err.strip()[:200]}")
        code, _, err = _git(self.s.repo_root, "worktree", "add", "--detach", str(self.root), "HEAD")
        if code != 0:
            raise RuntimeError(f"git worktree add 失败: {err.strip()[:200]}")
        self._baseline = self.diff()
        return self.worktree

    def run(self, cmd: list[str], timeout: int | None = None, cwd: str | None = None) -> RunResult:
        timeout = timeout or self.s.sandbox_timeout_s
        t0 = time.time()
        env = dict(os.environ)
        env["PYTHONPATH"] = str(self.worktree) + os.pathsep + env.get("PYTHONPATH", "")
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        try:
            p = subprocess.run(cmd, cwd=str(cwd or self.worktree), capture_output=True, text=True,
                               encoding="utf-8", errors="replace", timeout=timeout, env=env)
            return RunResult(p.returncode, p.stdout, p.stderr, time.time() - t0)
        except subprocess.TimeoutExpired as exc:
            return RunResult(-9, str(exc.stdout or ""), str(exc.stderr or ""), time.time() - t0, timed_out=True)
        except FileNotFoundError as exc:
            return RunResult(127, "", str(exc), time.time() - t0)

    def diff(self) -> str:
        """只返回**受版本控制**的改动。

        未跟踪文件（pytest 缓存、coverage 产物）不进 patch：
        否则 finalize 输出的 diff 会是不可应用的垃圾。
        """
        if not self.worktree.exists():
            return ""
        _, out, _ = _git(self.worktree, "diff", "HEAD")
        return out

    def untracked(self) -> list[str]:
        if not self.worktree.exists():
            return []
        code, out, _ = _git(self.worktree, "ls-files", "-o", "--exclude-standard")
        return [ln for ln in out.splitlines() if ln.strip()] if code == 0 else []

    def reset(self) -> None:
        if not self.worktree.exists():
            return
        _git(self.worktree, "checkout", "--", ".")
        _git(self.worktree, "clean", "-fd")

    def cleanup(self) -> None:
        if not self.worktree.exists():
            return
        _git(self.s.repo_root, "worktree", "remove", "--force", str(self.root))
        shutil.rmtree(self.root, ignore_errors=True)


_DOCKER_OK: bool | None = None


def docker_daemon_ok() -> bool:
    """CLI 存在 ≠ daemon 在跑。Docker Desktop 没启动时 `docker run` 会直接报 npipe 错，
    所以必须真问一次 daemon，并把结果缓存（每次 run 都探测会让延迟翻倍）。"""
    global _DOCKER_OK
    if _DOCKER_OK is not None:
        return _DOCKER_OK
    if shutil.which("docker") is None:
        _DOCKER_OK = False
        return False
    try:
        p = subprocess.run(["docker", "info", "--format", "{{.ServerVersion}}"],
                           capture_output=True, text=True, timeout=6)
        _DOCKER_OK = p.returncode == 0 and bool(p.stdout.strip())
    except Exception:  # noqa: BLE001
        _DOCKER_OK = False
    return _DOCKER_OK


class DockerSandbox(WorktreeSandbox):
    """容器内执行：--network none、repo 只读挂载、三限。

    注意：镜像里没有项目依赖，所以默认用 `python -m pytest` 常常会 fail import。
    真实使用时应把镜像换成项目自己的 CI 镜像（REPOPILOT_SANDBOX_IMAGE）。
    """

    kind = "docker"

    def __init__(self, settings: Settings, run_id: str | None = None) -> None:
        super().__init__(settings, run_id)
        self.container_name = f"repopilot-{self.run_id}"

    def available(self) -> bool:
        return docker_daemon_ok()

    def run(self, cmd: list[str], timeout: int | None = None, cwd: str | None = None) -> RunResult:
        timeout = timeout or self.s.sandbox_timeout_s
        args = [
            "docker", "run", "--rm", "--name", self.container_name,
            f"--network={self.s.sandbox_network}",
            f"--cpus={self.s.sandbox_cpus}",
            f"--memory={self.s.sandbox_memory}",
            "--pids-limit=512",
            "--security-opt=no-new-privileges",
            "-v", f"{self.s.repo_root}:/repo:ro",
            "-v", f"{self.worktree}:/work",
            "-w", "/work",
            "-e", "PYTHONPATH=/work",
            "-e", "PYTHONDONTWRITEBYTECODE=1",
            self.s.sandbox_image,
            *cmd,
        ]
        t0 = time.time()
        try:
            p = subprocess.run(args, capture_output=True, text=True, encoding="utf-8",
                               errors="replace", timeout=timeout + 20)
            return RunResult(p.returncode, p.stdout, p.stderr, time.time() - t0)
        except subprocess.TimeoutExpired:
            subprocess.run(["docker", "kill", self.container_name], capture_output=True)
            return RunResult(-9, "", "docker run timeout", time.time() - t0, timed_out=True)
        except FileNotFoundError:
            return RunResult(127, "", "docker 不可用", time.time() - t0)

    def run_python(self, module: str, *args: str, timeout: int | None = None) -> RunResult:
        return self.run([sys.executable, "-m", module, *args], timeout=timeout)


def get_sandbox(settings: Settings, run_id: str | None = None) -> Sandbox:
    """按配置选择沙箱。

    安全边界：`subprocess` 沙箱在你本机执行仓库代码，没有任何网络或资源隔离，
    因此它只接受**显式**指定（REPOPILOT_SANDBOX=subprocess）。`auto` 模式在 Docker
    daemon 不可用时直接报错，而不是静默降级——执行陌生仓库代码前必须做一次有意识的选择。
    """
    mode = settings.sandbox
    if mode == "docker":
        return DockerSandbox(settings, run_id)
    if mode == "subprocess":
        log.warning("使用 subprocess 沙箱：无网络/资源隔离，只应在可信仓库上使用")
        return WorktreeSandbox(settings, run_id)
    docker = DockerSandbox(settings, run_id)
    if docker.available():
        return docker
    raise RuntimeError(
        "Docker daemon 未运行，且未显式允许 subprocess 沙箱。"
        "执行陌生仓库代码前请启动 Docker，或设置 REPOPILOT_SANDBOX=subprocess 自行承担风险。"
    )
