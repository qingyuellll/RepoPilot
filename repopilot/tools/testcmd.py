"""测试与编译命令解析：按语言和构建系统生成 argv，并分类退出码。

支持 pytest、Maven、Gradle、Go test、CTest、Make 与显式命令模板。
所有命令都以 argv 列表执行，不经过 shell；目标路径只接受仓库内相对路径，
类名与方法名是普通标识符，二者都不会被拼进 shell 字符串。

配置优先级：
1. 本次 run 传入的命令（形如 `mvn ... test`、`pytest`、`go test ./...`）；
2. `REPOPILOT_TEST_CMD` 命令模板，支持 `{target}` 占位符；
3. 其余输入按测试目标处理，由构建文件自动选择 runner。
"""
from __future__ import annotations

import os
import re
import shlex
import sys
from dataclasses import dataclass
from pathlib import Path

from ..languages import language_for_path
from ..sandbox.base import RunResult

PYTEST_TARGET_DEFAULT = "tests/"
PYTEST_ISOLATION = ("-p", "no:cacheprovider", "-o", "addopts=",
                    "-q", "--tb=short", "--maxfail=5", "-rf")

_KNOWN_RUNNERS = {
    "pytest": "pytest",
    "py.test": "pytest",
    "mvn": "maven",
    "mvn.cmd": "maven",
    "mvnw": "maven",
    "mvnw.cmd": "maven",
    "gradle": "gradle",
    "gradle.bat": "gradle",
    "gradlew": "gradle",
    "gradlew.bat": "gradle",
    "go": "go",
    "ctest": "ctest",
    "make": "make",
    "cargo": "cargo",
    "npm": "custom",
    "pnpm": "custom",
    "yarn": "custom",
    "dotnet": "custom",
    "bazel": "custom",
    "bazelisk": "custom",
}

_RUNNER_LANG = {
    "pytest": "python", "maven": "java", "gradle": "java", "go": "go",
    "ctest": "c", "make": "c", "cargo": "rust", "custom": "",
}

# 仓库里没有该语言的构建文件时使用的默认 runner
_DEFAULT_RUNNER = {"python": "pytest", "java": "maven", "go": "go", "c": "make",
                   "rust": "cargo"}

_BUILD_MARKERS = (
    "pom.xml", "build.gradle", "build.gradle.kts", "settings.gradle",
    "settings.gradle.kts", "mvnw", "gradlew", "go.mod", "CMakeLists.txt",
    "Makefile", "pyproject.toml", "setup.py", "pytest.ini", "tox.ini",
)

_PY_MARKERS = frozenset({"pyproject.toml", "setup.py", "pytest.ini", "tox.ini"})
_MARKER_RUNNER = {
    "pom.xml": "maven", "mvnw": "maven",
    "build.gradle": "gradle", "build.gradle.kts": "gradle",
    "settings.gradle": "gradle", "settings.gradle.kts": "gradle", "gradlew": "gradle",
    "go.mod": "go",
    "CMakeLists.txt": "ctest",
    "Makefile": "make",
}


class UnsupportedRepo(ValueError):
    """仓库没有可识别的测试构建文件，需要用显式测试命令指定 runner。"""


@dataclass(frozen=True, slots=True)
class TestCommand:
    argv: tuple[str, ...]
    cwd: str
    runner: str
    lang: str
    base: str

    def describe(self) -> str:
        where = self.base or "."
        return f"{self.runner} [{where}] {' '.join(self.argv)}"


@dataclass(frozen=True, slots=True)
class ProjectLayout:
    base: Path          # 构建文件所在目录
    marker: str        # 命中的构建文件；空字符串表示未命中
    runner: str
    lang: str


# ---------------------------------------------------------------- 公共路径
def repo_dir(ctx) -> Path:
    root = getattr(ctx, "worktree", None)
    if root and Path(root).exists():
        return Path(root)
    sandbox = getattr(ctx, "sandbox", None)
    if sandbox is not None and Path(getattr(sandbox, "repo_dir", sandbox.worktree)).exists():
        return Path(sandbox.repo_dir)
    return ctx.settings.repo_root


def python_exe(ctx) -> str:
    """目标仓库使用的 Python：显式配置 > worktree/.venv > 仓库根/.venv > 当前解释器。"""
    if getattr(getattr(ctx, "sandbox", None), "kind", "") == "docker":
        return "python"
    override = getattr(ctx.settings, "repo_python", None)
    if override:
        return str(override)
    roots = (repo_dir(ctx), ctx.settings.repo_root)
    for root in roots:
        for rel in (Path(".venv/Scripts/python.exe"), Path(".venv/bin/python")):
            candidate = root / rel
            if candidate.is_file():
                return str(candidate)
    return sys.executable


def py_module(ctx, module: str, *args: str) -> list[str]:
    return [python_exe(ctx), "-m", module, *args]


def rel_worktree(ctx, base: Path) -> str:
    """构建目录在 worktree 内的相对路径；worktree 根显示为 '.'。

    这个值同时用于命令的 cwd 与面向人的展示标签，避免把运行期哈希目录名
    （worktree 以 run_id 命名）当成仓库子目录。
    """
    worktree = Path(getattr(ctx.sandbox, "worktree", base)).resolve()
    try:
        rel = base.resolve().relative_to(worktree).as_posix()
    except ValueError:
        return "."
    return rel or "."


# ---------------------------------------------------------------- 目标清洗
def clean_target(target: str | None) -> str:
    value = (target or "").strip().replace("\\", "/")
    if any(ch in value for ch in "\x00\r\n"):
        raise ValueError("测试目标包含非法字符")
    if re.match(r"^[A-Za-z]:/", value) or value.startswith("/"):
        raise ValueError(f"测试目标必须是仓库内相对路径或用例标识符: {target}")
    if ".." in Path(value).parts:
        raise ValueError(f"测试目标越界: {target}")
    return value


def looks_like_command(spec: str) -> bool:
    text = (spec or "").strip()
    if not text:
        return False
    try:
        parts = shlex.split(text)
    except ValueError as exc:
        raise ValueError(f"命令模板无法解析: {exc}") from exc
    if not parts:
        return False
    raw_first = parts[0].replace("\\", "/")
    first = Path(raw_first).name.lower()
    if first in _KNOWN_RUNNERS:
        return True
    # 仓库内脚本用 ./script 显式声明；../ 表示越界路径，按测试目标校验并拒绝
    return raw_first.startswith("./") and ".." not in Path(raw_first).parts


def runner_from_argv(argv: list[str]) -> str:
    if not argv:
        return "custom"
    first = Path(argv[0].replace("\\", "/")).name.lower()
    if first == "python" and "-m" in argv:
        index = argv.index("-m")
        if index + 1 < len(argv):
            return _KNOWN_RUNNERS.get(Path(argv[index + 1]).name.lower(), "custom")
    if first == "go" and len(argv) > 1 and argv[1] == "test":
        return "go"
    return _KNOWN_RUNNERS.get(first, "custom")


# ---------------------------------------------------------------- 构建文件发现
def _target_base_candidates(ctx, target: str) -> list[Path]:
    root = repo_dir(ctx)
    candidates: list[Path] = []
    if target and ("/" in target or language_for_path(target) is not None):
        raw = root / target
        cursor = raw.parent if raw.suffix or not raw.is_dir() else raw
        while cursor.is_relative_to(root):
            candidates.append(cursor)
            if cursor == root:
                break
            cursor = cursor.parent
    candidates.append(root)
    try:
        children = sorted(p for p in root.iterdir()
                          if p.is_dir() and not p.name.startswith("."))
    except OSError:
        children = []
    candidates.extend(children)
    seen: set[str] = set()
    unique: list[Path] = []
    for path in candidates:
        key = str(path.resolve())
        if key not in seen:
            seen.add(key)
            unique.append(path)
    return unique


def detect_project(ctx, target: str = "",
                   prefer_runner: str = "") -> ProjectLayout:
    """按目标语言优先选择构建系统。

    多语言仓库常在根目录同时放 `pom.xml` 与 `pyproject.toml`；目标带源码扩展名时，
    先找与目标语言一致的构建文件，再退回该语言的默认 runner。显式命令用
    `prefer_runner` 指定 runner，构建目录按该 runner 的构建文件定位。
    """
    target_lang = language_for_path(target) if target else ""
    candidates = _target_base_candidates(ctx, target)

    def scan(match_lang: str, want_runner: str = "") -> ProjectLayout | None:
        for base in candidates:
            for marker in _BUILD_MARKERS:
                if not (base / marker).is_file():
                    continue
                runner = _MARKER_RUNNER.get(marker)
                if runner is None and marker in _PY_MARKERS:
                    runner = "pytest"
                if not runner:
                    continue
                if want_runner and runner != want_runner:
                    continue
                runner_lang = _RUNNER_LANG.get(runner, "")
                if match_lang and runner_lang != match_lang:
                    continue
                return ProjectLayout(base, marker, runner, runner_lang)
        return None

    if prefer_runner:
        preferred = scan("", prefer_runner)
        if preferred is not None:
            return preferred
    if target_lang:
        matched = scan(target_lang)
        if matched is not None:
            return matched
        # 目标语言没有对应构建文件时，用该语言的默认 runner，不借用其他语言
        default = _DEFAULT_RUNNER.get(target_lang, "")
        return ProjectLayout(repo_dir(ctx), "", default, target_lang)
    found = scan("")
    if found is not None:
        return found
    return ProjectLayout(repo_dir(ctx), "", "", "")


# ---------------------------------------------------------------- 命令构造
def _in_container(ctx) -> bool:
    return getattr(getattr(ctx, "sandbox", None), "kind", "") == "docker"


def _wrapper(ctx, base: Path, windows: str, posix: str, fallback: str) -> str:
    """仓库内 wrapper 的调用形式，按执行环境选择。

    容器与 POSIX 用 `./mvnw`：裸 `mvnw` 不会被 execvp 在 cwd 找到。
    Windows 子进程用带扩展名的 `mvnw.cmd`，由沙箱按 cwd 解析成绝对路径。
    当前环境对应的 wrapper 不存在时，退回 PATH 里的全局命令。
    """
    if not _in_container(ctx) and os.name == "nt":
        return windows if (base / windows).is_file() else fallback
    return f"./{posix}" if (base / posix).is_file() else fallback


def _maven_exe(ctx, base: Path) -> str:
    return _wrapper(ctx, base, "mvnw.cmd", "mvnw", "mvn") if \
        (base / "mvnw.cmd").is_file() or (base / "mvnw").is_file() else "mvn"


def _gradle_exe(ctx, base: Path) -> str:
    return _wrapper(ctx, base, "gradlew.bat", "gradlew", "gradle") if \
        (base / "gradlew.bat").is_file() or (base / "gradlew").is_file() else "gradle"


def _java_pattern(target: str) -> str:
    value = target.strip()
    if not value or value in (".", "./"):
        return ""
    node = ""
    for sep in ("::", "#"):
        if sep in value:
            value, node = value.split(sep, 1)
            break
    if value.endswith(".java"):
        value = value[:-5]
    value = value.rstrip("/")
    if "/" in value:
        value = value.rsplit("/", 1)[-1]
    if node:
        return f"{value}#{node}"
    return value


def _gradle_pattern(target: str) -> str:
    pattern = _java_pattern(target)
    if not pattern or "#" in pattern:
        return pattern
    return pattern if "." in pattern else f"*{pattern}"


def _go_args(ctx, target: str) -> tuple[str, list[str]]:
    value = target.strip()
    if not value or value == ".":
        return "./...", []
    if value.startswith("./") or value.endswith("/..."):
        return value, []
    if value.endswith(".go"):
        value = value.rsplit("/", 1)[0] if "/" in value else "."
        return (f"./{value}" if value not in (".", "") else "./..."), []
    if "/" not in value and not value.startswith("."):
        # 裸词既可能是仓库内的包目录（如 svc），也可能是测试函数名（如 TestCheckout）。
        if (repo_dir(ctx) / value).is_dir():
            return f"./{value}", []
        return "./...", ["-run", f"^{value}$"]
    package = value if value.startswith("./") else f"./{value}"
    return package, []


def _ctest_args(ctx, base: Path, target: str) -> list[str]:
    build_dir = ""
    for name in ("build", "cmake-build-debug", "cmake-build-release", "out"):
        if (base / name).is_dir():
            build_dir = rel_worktree(ctx, base / name)
            break
    argv = ["ctest", "--output-on-failure"]
    if build_dir:
        argv += ["--test-dir", build_dir]
    if target:
        name = target.rsplit("/", 1)[-1]
        name = re.sub(r"\.(c|h|cc|cpp)$", "", name)
        argv += ["-R", name]
    return argv


def _argv_for(ctx, layout: ProjectLayout, target: str) -> list[str]:
    base = layout.base
    runner = layout.runner
    if runner == "pytest":
        argv = py_module(ctx, "pytest", *PYTEST_ISOLATION)
        if target and target not in (".", "./"):
            argv += ["--", target]
        return argv
    if runner == "maven":
        argv = [_maven_exe(ctx, base), "-B", "-DfailIfNoTests=false",
                "-DskipTests=false", "-Dmaven.test.skip=false",
                "-DtestFailureIgnore=false"]
        pattern = _java_pattern(target)
        if pattern:
            argv.append(f"-Dtest={pattern}")
        return argv + ["test"]
    if runner == "gradle":
        argv = [_gradle_exe(ctx, base), "test", "--console=plain"]
        pattern = _gradle_pattern(target)
        if pattern:
            argv += ["--tests", pattern]
        return argv
    if runner == "go":
        package, extra = _go_args(ctx, target)
        return ["go", "test", "-count=1", *extra, package]
    if runner == "ctest":
        return _ctest_args(ctx, base, target)
    if runner == "make":
        return ["make", "test"]
    raise UnsupportedRepo(
        f"未找到可用的测试构建文件（{', '.join(_BUILD_MARKERS)}）；"
        "请用 --test 传入完整命令，或设置 REPOPILOT_TEST_CMD")


def _command_from_template(ctx, template: str, target: str) -> TestCommand:
    argv = shlex.split(template)
    if not argv:
        raise ValueError("命令模板为空")
    runner = runner_from_argv(argv)
    lang = _RUNNER_LANG.get(runner, "") or (language_for_path(target) if target else "")
    if "{target}" in template:
        argv = [part.replace("{target}", target) for part in argv]
    elif target:
        if runner == "pytest":
            argv += ["--", target]
        elif runner == "go":
            package, extra = _go_args(ctx, target)
            argv += [*extra, package]
    layout = detect_project(ctx, target, prefer_runner=runner)
    base = layout.base if layout.marker else repo_dir(ctx)
    return TestCommand(tuple(argv), rel_worktree(ctx, base), runner, lang,
                       rel_worktree(ctx, base))


# ---------------------------------------------------------------- 入口
def resolve_test_command(ctx, spec: str | None = None) -> TestCommand:
    raw = (spec or "").strip()
    if raw and looks_like_command(raw):
        return _command_from_template(ctx, raw, "")
    target = clean_target(raw)
    template = getattr(ctx.settings, "test_command", None)
    if template and looks_like_command(template):
        return _command_from_template(ctx, template, target)
    layout = detect_project(ctx, target)
    if not layout.runner:
        raise UnsupportedRepo(
            "未识别的语言或构建系统。请用 --test 传入完整命令，"
            "或在仓库根提供 pom.xml / build.gradle / go.mod / CMakeLists.txt / Makefile / pyproject.toml")
    argv = _argv_for(ctx, layout, target)
    return TestCommand(tuple(argv), rel_worktree(ctx, layout.base), layout.runner,
                       layout.lang, rel_worktree(ctx, layout.base))


def resolve_lint_command(ctx) -> TestCommand | None:
    layout = detect_project(ctx)
    if layout.runner == "maven":
        return TestCommand((_maven_exe(ctx, layout.base), "-B", "-DskipTests", "compile"),
                           rel_worktree(ctx, layout.base), "maven", "java",
                           rel_worktree(ctx, layout.base))
    if layout.runner == "gradle":
        return TestCommand((_gradle_exe(ctx, layout.base), "classes", "--console=plain"),
                           rel_worktree(ctx, layout.base), "gradle", "java",
                           rel_worktree(ctx, layout.base))
    if layout.runner == "go":
        return TestCommand(("go", "build", "./..."), rel_worktree(ctx, layout.base),
                           "go", "go", rel_worktree(ctx, layout.base))
    if layout.runner == "ctest":
        build = next((layout.base / n for n in ("build", "cmake-build-debug", "out")
                      if (layout.base / n).is_dir()), None)
        if build is not None:
            return TestCommand(("cmake", "--build", rel_worktree(ctx, build)),
                               rel_worktree(ctx, layout.base), "cmake", "c",
                               rel_worktree(ctx, layout.base))
        return TestCommand(("make", "-s"), rel_worktree(ctx, layout.base),
                           "make", "c", rel_worktree(ctx, layout.base))
    if layout.runner == "make":
        return TestCommand(("make", "-s"), rel_worktree(ctx, layout.base),
                           "make", "c", rel_worktree(ctx, layout.base))
    return None


# ---------------------------------------------------------------- 结果分类
_NO_TESTS = (
    "no tests were executed", "no tests to run", "no tests found",
    "no test files", "no test cases", "collected 0 items", "0 tests found",
)
# `go test ./...` 会为没有测试文件的包打印 `? pkg [no test files]`，
# 同时为真正跑过测试的包打印 `ok pkg 0.01s`（命中缓存时是 `ok pkg (cached)`）。
# 只要存在后者，本次验证就执行了测试，不能因为混合输出判成 no_tests。
_GO_TESTS_RAN = re.compile(r"^ok\s+\S+\s+(?:\(cached\)|[0-9.]+s)", re.M)
_COMPILE_ERRORS = ("compilation error", "compile failed", "compilation failure",
                   "could not resolve", "cannot find symbol", "syntax error")
# 构建配置把测试跳过的输出：退出码为 0 且没有执行任何用例，按 no_tests 分类。
_SKIPPED_TESTS = re.compile(
    r"tests? (?:are|were) skipped|skipping tests|> task :[\w:-]*test[\w:-]* skipped")
# 每个 runner 的“确实执行了用例”证据：退出码 0 需要配合正数用例计数才算通过。
_PYTEST_PASSED = re.compile(r"(\d+)\s+passed\b")
_MAVEN_TEST_RUN = re.compile(
    r"tests run:\s*(\d+)(?:,\s*failures:\s*\d+)?(?:,\s*errors:\s*\d+)?"
    r"(?:,\s*skipped:\s*(\d+))?")
_CTEST_RAN = re.compile(r"tests passed,\s*\d+\s+tests failed out of (\d+)")


def _maven_executed(out: str) -> int:
    total = 0
    for match in _MAVEN_TEST_RUN.finditer(out):
        skipped = int(match.group(2) or 0)
        total += max(0, int(match.group(1)) - skipped)
    return total


def classify(res: RunResult, runner: str) -> str:
    out = ((res.out or "") + "\n" + (res.err or "")).lower()
    if res.timed_out:
        return "timeout"
    if res.code == 127 or "no module named" in out or "is not recognized" in out \
            or "command not found" in out:
        return "unavailable"
    if runner in ("maven", "gradle", "cmake"):
        if any(marker in out for marker in _COMPILE_ERRORS):
            return "error"
        if any(marker in out for marker in _NO_TESTS) or _SKIPPED_TESTS.search(out):
            return "no_tests"
        if res.code != 0:
            return "failed"
        if runner == "maven":
            return "passed" if _maven_executed(out) > 0 else "no_tests"
        if runner == "gradle":
            return "passed" if "build successful" in out else "no_tests"
        return "passed"
    if runner == "go":
        if res.code != 0:
            return "failed"
        if _GO_TESTS_RAN.search(out):
            return "passed"
        return "no_tests"
    if runner == "ctest":
        if res.code != 0:
            return "failed"
        if "no tests were found" in out:
            return "no_tests"
        match = _CTEST_RAN.search(out)
        return "passed" if match and int(match.group(1)) > 0 else "no_tests"
    if runner == "make":
        return "passed" if res.code == 0 else "failed"
    if runner == "pytest":
        if res.code == 0:
            ran = sum(int(m.group(1)) for m in _PYTEST_PASSED.finditer(out))
            return "passed" if ran > 0 else "no_tests"
        if res.code == 5:
            return "no_tests"
        if res.code == 1:
            return "failed"
        return "error"
    return "passed" if res.code == 0 else "failed"
