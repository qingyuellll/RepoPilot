"""多语言能力：语言登记、符号解析、导入解析、测试命令、路径基准、语言分派。"""
from __future__ import annotations

import dataclasses
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from repopilot.agent.nodes import AgentRuntime
from repopilot.agent.team import TeamAgent
from repopilot.config import Settings
from repopilot.indexer.imports import ImportResolver
from repopilot.indexer.parser import parse_text, parser_backend
from repopilot.indexer.store import Store
from repopilot.languages import (group_paths_by_language, is_source_file, is_test_path,
                                 language_for_path, source_extensions)
from repopilot.sandbox.base import DockerSandbox, RunResult, WorktreeSandbox
from repopilot.tools.testcmd import (classify, clean_target, rel_worktree,
                                     resolve_test_command)


# ---------------------------------------------------------------- 语言登记
def test_language_registry_detects_extensions_and_tests():
    assert language_for_path("pkg/app.py") == "python"
    assert language_for_path("src/main/java/com/x/Foo.java") == "java"
    assert language_for_path("native/lib.c") == "c"
    assert language_for_path("cmd/server/main.go") == "go"
    assert language_for_path("README.md") is None

    assert is_source_file("Foo.java")
    assert is_source_file("helper.c")
    assert is_source_file("main_test.go")
    assert not is_source_file("pom.xml")

    assert is_test_path("tests/test_app.py")
    assert is_test_path("src/test/java/com/x/FooTest.java")
    assert is_test_path("service/user_test.go")
    assert not is_test_path("src/main/java/com/x/Foo.java")

    extensions = set(source_extensions())
    assert {".py", ".java", ".c", ".h", ".go"} <= extensions


def test_group_paths_by_language_preserves_order():
    groups = group_paths_by_language([
        "cmd/main.go", "pkg/app.py", "src/Foo.java", "native/lib.c", "README.md"])
    assert list(groups) == ["go", "python", "java", "c"]
    assert groups["go"] == ["cmd/main.go"]


# ---------------------------------------------------------------- 符号解析
JAVA_SOURCE = """package com.demo;
import java.util.List;
public class Demo {
    private int count;
    public int greet(String name) {
        return helper(name);
    }
    private int helper(String n) { return n.length(); }
}
"""

C_SOURCE = """#include "util.h"
struct Point { int x; int y; };
static int add(int a, int b) {
    return a + b;
}
int main(void) { return add(1, 2); }
"""

GO_SOURCE = """package demo
import "fmt"
type Server struct { Name string }
func (s *Server) Start() error { return nil }
func main() { fmt.Println("hi") }
"""


def _names(pf) -> set[str]:
    return {s.name for s in pf.symbols}


def test_java_symbols_and_imports():
    pf = parse_text("java", JAVA_SOURCE, "src/main/java/com/demo/Demo.java")
    assert {"Demo", "greet", "helper"} <= _names(pf)
    assert pf.lang == "java"
    assert ("src/main/java/com/demo/Demo.java", "java.util.List") in pf.imports
    method = next(s for s in pf.symbols if s.name == "greet")
    assert method.kind == "method"
    assert method.qualname == "Demo.greet"


def test_c_symbols_and_includes():
    pf = parse_text("c", C_SOURCE, "src/main.c")
    assert {"Point", "add", "main"} <= _names(pf)
    assert ("src/main.c", "util.h") in pf.imports


def test_go_symbols_and_method_receiver():
    pf = parse_text("go", GO_SOURCE, "cmd/main.go")
    assert {"Server", "Start", "main"} <= _names(pf)
    start = next(s for s in pf.symbols if s.name == "Start")
    assert start.kind == "method"
    assert start.qualname == "Server.Start"


@pytest.mark.parametrize("lang,source,rel,expected", [
    ("java", JAVA_SOURCE, "Demo.java", {"Demo", "greet"}),
    ("c", C_SOURCE, "main.c", {"Point", "add", "main"}),
    ("go", GO_SOURCE, "main.go", {"Server", "Start", "main"}),
])
def test_regex_fallback_matches_tree_sitter_symbols(monkeypatch, lang, source, rel, expected):
    import repopilot.indexer.parser as parser_mod

    monkeypatch.setattr(parser_mod, "_ts_parser", lambda _lang: None)
    pf = parse_text(lang, source, rel)
    assert expected <= _names(pf)
    assert parser_backend(lang) == "regex"


# ---------------------------------------------------------------- 导入解析
def test_import_resolver_python_java_go_c():
    files = [
        "pkg/a.py", "pkg/b.py",
        "src/main/java/com/x/A.java", "src/main/java/com/x/B.java",
        "internal/util/helper.go", "cmd/main.go",
        "src/main.c", "src/util.h",
    ]
    r = ImportResolver(files)
    assert r.resolve("pkg/a.py", "pkg.b") == ["pkg/b.py"]
    assert r.resolve("src/main/java/com/x/A.java", "com.x.B") == ["src/main/java/com/x/B.java"]
    assert r.resolve("src/main/java/com/x/A.java", "com.x.*") == [
        "src/main/java/com/x/A.java", "src/main/java/com/x/B.java"]
    assert r.resolve("cmd/main.go", "github.com/demo/internal/util") == ["internal/util/helper.go"]
    assert r.resolve("src/main.c", "util.h") == ["src/util.h"]


# ---------------------------------------------------------------- 索引语言字段
def test_store_derives_language_from_path(tmp_path):
    store = Store(tmp_path / "index.db")
    try:
        store.upsert_file("cmd/main.go", "sha", 1.0, 10, False, "")
        store.upsert_file("src/Foo.java", "sha", 1.0, 10, True, "")
        rows = store.file_rows()
        assert rows["cmd/main.go"]["lang"] == "go"
        assert rows["src/Foo.java"]["lang"] == "java"
        assert rows["src/Foo.java"]["is_test"] == 1
    finally:
        store.close()


# ---------------------------------------------------------------- 测试命令
def _ctx(root: Path, settings: Settings | None = None) -> SimpleNamespace:
    return SimpleNamespace(
        worktree=root,
        sandbox=SimpleNamespace(worktree=root, repo_dir=root, kind="subprocess"),
        settings=settings or Settings.load(root, root / ".data"),
    )


def test_maven_and_gradle_commands(tmp_path):
    maven = tmp_path / "maven"
    maven.mkdir()
    (maven / "pom.xml").write_text("<project/>", encoding="utf-8")
    tc = resolve_test_command(_ctx(maven), "com.demo.DemoTest#greet")
    assert tc.runner == "maven"
    assert Path(tc.argv[0].replace("\\", "/")).name.startswith("mvn")
    assert "-Dtest=com.demo.DemoTest#greet" in tc.argv
    assert tc.cwd == "."

    gradle = tmp_path / "gradle"
    gradle.mkdir()
    (gradle / "build.gradle").write_text("plugins {}\n", encoding="utf-8")
    tc = resolve_test_command(_ctx(gradle), "DemoTest")
    assert tc.runner == "gradle"
    assert "--tests" in tc.argv
    assert tc.argv[tc.argv.index("--tests") + 1] == "*DemoTest"


def test_polyglot_repo_picks_runner_matching_target_language(tmp_path):
    (tmp_path / "pom.xml").write_text("<project/>", encoding="utf-8")
    (tmp_path / "pyproject.toml").write_text("[project]\nname='demo'\n", encoding="utf-8")
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "app.py").write_text("def test_x(): pass\n", encoding="utf-8")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "DemoTest.java").write_text("class DemoTest {}\n", encoding="utf-8")

    ctx = _ctx(tmp_path)
    assert resolve_test_command(ctx, "pkg/app.py").runner == "pytest"
    assert resolve_test_command(ctx, "src/DemoTest.java").runner == "maven"
    assert resolve_test_command(ctx, "com.demo.DemoTest").runner == "maven"


def test_target_language_falls_back_to_its_own_runner(tmp_path):
    (tmp_path / "pom.xml").write_text("<project/>", encoding="utf-8")
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "app.py").write_text("def test_x(): pass\n", encoding="utf-8")
    (tmp_path / "cmd").mkdir()
    (tmp_path / "cmd" / "main.go").write_text("package main\n", encoding="utf-8")
    (tmp_path / "native").mkdir()
    (tmp_path / "native" / "lib.c").write_text("int f(void) { return 0; }\n", encoding="utf-8")

    ctx = _ctx(tmp_path)
    assert resolve_test_command(ctx, "pkg/app.py").runner == "pytest"
    assert resolve_test_command(ctx, "cmd/main.go").runner == "go"
    assert resolve_test_command(ctx, "native/lib.c").runner == "make"


def test_explicit_command_uses_matching_build_directory(tmp_path):
    (tmp_path / "pom.xml").write_text("<project/>", encoding="utf-8")
    svc = tmp_path / "svc"
    svc.mkdir()
    (svc / "build.gradle").write_text("plugins {}\n", encoding="utf-8")

    ctx = _ctx(tmp_path)
    gradle = resolve_test_command(ctx, "gradle test")
    assert gradle.runner == "gradle"
    assert gradle.cwd == "svc"

    maven = resolve_test_command(ctx, "mvn -B test")
    assert maven.runner == "maven"
    assert maven.cwd == "."


def test_repo_wrapper_form_and_executable_resolution(tmp_path):
    from repopilot.sandbox import base as sb
    from repopilot.tools.testcmd import _gradle_exe, _maven_exe

    maven = tmp_path / "maven"
    maven.mkdir()
    (maven / "mvnw.cmd").write_text("@echo off\n", encoding="utf-8")
    (maven / "mvnw").write_text("#!/bin/sh\n", encoding="utf-8")
    local = _ctx(maven)
    assert _maven_exe(local, maven) == ("mvnw.cmd" if os.name == "nt" else "./mvnw")
    container = SimpleNamespace(
        worktree=maven,
        sandbox=SimpleNamespace(worktree=maven, repo_dir=maven, kind="docker"),
        settings=local.settings)
    assert _maven_exe(container, maven) == "./mvnw"

    gradle = tmp_path / "gradle"
    gradle.mkdir()
    (gradle / "gradlew.bat").write_text("@echo off\n", encoding="utf-8")
    (gradle / "gradlew").write_text("#!/bin/sh\n", encoding="utf-8")
    assert _gradle_exe(local, gradle) == ("gradlew.bat" if os.name == "nt" else "./gradlew")
    assert _gradle_exe(container, gradle) == "./gradlew"

    windows_only = tmp_path / "winonly"
    windows_only.mkdir()
    (windows_only / "mvnw.cmd").write_text("@echo off\n", encoding="utf-8")
    assert _maven_exe(local, windows_only) == ("mvnw.cmd" if os.name == "nt" else "mvn")
    assert _maven_exe(container, windows_only) == "mvn"

    argv = sb._resolve_exe(["mvnw", "test"], str(maven))
    if os.name == "nt":
        assert Path(argv[0]).name == "mvnw.cmd"
        assert Path(argv[0]).is_file()
        hijack = maven / "repopilot-probe.cmd"
        hijack.write_text("@echo off\n", encoding="utf-8")
        assert sb._resolve_exe(["repopilot-probe"], str(maven))[0] == str(hijack)
        assert sb._resolve_exe(["repopilot-probe"], str(maven),
                               search_cwd=False) == ["repopilot-probe"]
    else:
        assert argv == ["mvnw", "test"]


def test_go_and_pytest_commands(tmp_path):
    go = tmp_path / "go"
    go.mkdir()
    (go / "go.mod").write_text("module demo\n", encoding="utf-8")
    tc = resolve_test_command(_ctx(go), "TestCheckout")
    assert tc.runner == "go"
    assert tc.argv[:3] == ("go", "test", "-count=1")
    assert "-run" in tc.argv
    assert tc.argv[-1] == "./..."

    py = tmp_path / "py"
    (py / "tests").mkdir(parents=True)
    (py / "pyproject.toml").write_text("[project]\nname='demo'\n", encoding="utf-8")
    tc = resolve_test_command(_ctx(py), "tests/test_app.py")
    assert tc.runner == "pytest"
    assert "-m" in tc.argv and "pytest" in tc.argv
    assert tc.argv[-1] == "tests/test_app.py"


def test_explicit_command_and_settings_template(tmp_path):
    go = tmp_path / "go"
    go.mkdir()
    (go / "go.mod").write_text("module demo\n", encoding="utf-8")
    ctx = _ctx(go)
    tc = resolve_test_command(ctx, "go test ./... -run TestCheckout")
    assert tc.runner == "go"
    assert tc.argv == ("go", "test", "./...", "-run", "TestCheckout")

    settings = dataclasses.replace(ctx.settings, test_command="go test ./... -run {target}")
    ctx = _ctx(go, settings)
    tc = resolve_test_command(ctx, "TestCheckout")
    assert tc.argv[-1] == "TestCheckout"

    with pytest.raises(ValueError):
        clean_target("../outside.py")
    with pytest.raises(ValueError):
        clean_target("/abs/path.py")


# ---------------------------------------------------------------- 路径基准统一
def _git(cwd: Path, *args: str) -> None:
    subprocess.run(["git", "-C", str(cwd), *args], check=True, capture_output=True,
                   text=True, encoding="utf-8", errors="replace")


def test_repo_subdir_shares_base_with_worktree(tmp_path):
    git_root = tmp_path / "project"
    module = git_root / "service"
    module.mkdir(parents=True)
    (module / "pom.xml").write_text("<project/>", encoding="utf-8")
    (module / "App.java").write_text("class App {}\n", encoding="utf-8")
    _git(git_root, "init", "-q")
    _git(git_root, "-c", "user.name=Test", "-c", "user.email=test@example.com",
         "add", "-A")
    _git(git_root, "-c", "user.name=Test", "-c", "user.email=test@example.com",
         "commit", "-q", "-m", "init")

    data = tmp_path / "data"
    settings = Settings.load(module, data)
    assert settings.git_root == git_root.resolve()
    assert settings.repo_subdir == "service"

    sandbox = WorktreeSandbox(settings, "subdirtest01")
    try:
        sandbox.setup()
        assert sandbox.repo_dir == sandbox.worktree / "service"
        (sandbox.repo_dir / "App.java").write_text("class App { int v; }\n", encoding="utf-8")
        diff = sandbox.diff()
        assert "App.java" in diff
        assert "service/App.java" not in diff, "补丁路径相对 --repo 子目录"
    finally:
        sandbox.cleanup()


def test_classify_runner_results():
    passed = RunResult(0, "Tests run: 1, Failures: 0", "", kind="")
    assert classify(passed, "maven") == "passed"
    failed = RunResult(1, "Tests run: 1, Failures: 1", "", kind="")
    assert classify(failed, "maven") == "failed"
    compile_error = RunResult(1, "[ERROR] cannot find symbol", "", kind="")
    assert classify(compile_error, "maven") == "error"
    no_tests = RunResult(0, "No tests were executed", "", kind="")
    assert classify(no_tests, "maven") == "no_tests"
    go_pass = RunResult(0, "ok demo/pkg 0.01s", "", kind="")
    assert classify(go_pass, "go") == "passed"
    go_no_tests = RunResult(0, "no test files", "", kind="")
    assert classify(go_no_tests, "go") == "no_tests"
    go_mixed = RunResult(0, ("?   demo/llm     [no test files]\n"
                             "ok  demo/guide  2.66s\n"
                             "?   demo/util    [no test files]\n"), "", kind="")
    assert classify(go_mixed, "go") == "passed", "多包输出里存在真实测试结果时不能判成 no_tests"
    go_cached = RunResult(0, "ok  demo/guide  (cached)\n", "", kind="")
    assert classify(go_cached, "go") == "passed"
    pytest_skip = RunResult(5, "no tests ran", "", kind="")
    assert classify(pytest_skip, "pytest") == "no_tests"
    missing = RunResult(127, "", "not found", kind="")
    assert classify(missing, "maven") == "unavailable"


# ---------------------------------------------------------------- 多动作落盘
def test_apply_runs_every_language_action_in_shared_base(tmp_path):
    git_root = tmp_path / "project"
    module = git_root / "svc"
    module.mkdir(parents=True)
    (module / "main.py").write_text("print('x')\n", encoding="utf-8")
    _git(git_root, "init", "-q")
    _git(git_root, "-c", "user.name=Test", "-c", "user.email=test@example.com",
         "add", "-A")
    _git(git_root, "-c", "user.name=Test", "-c", "user.email=test@example.com",
         "commit", "-q", "-m", "init")

    settings = Settings.load(module, tmp_path / "data")
    sandbox = WorktreeSandbox(settings, "multiiron01")
    sandbox.setup()
    runtime = AgentRuntime(settings, SimpleNamespace(), SimpleNamespace(),
                           SimpleNamespace(), SimpleNamespace(), sandbox,
                           SimpleNamespace(), SimpleNamespace())
    state = {
        "pending_action": {},
        "pending_actions": [
            {"kind": "tool", "tool": "create_file",
             "args": {"path": "pkg/alpha.py", "content": "VALUE = 1\n"}, "lang": "python"},
            {"kind": "tool", "tool": "create_file",
             "args": {"path": "cmd/beta.go", "content": "package cmd\n"}, "lang": "go"},
        ],
        "scratchpad": [], "tool_calls": [], "no_patch_streak": 0, "run_id": "multiiron01",
    }
    try:
        result = runtime.apply(state)
        assert result["stage"] == "verify"
        assert len(result["tool_calls"]) == 2
        assert (sandbox.repo_dir / "pkg" / "alpha.py").is_file()
        assert (sandbox.repo_dir / "cmd" / "beta.go").is_file()
        assert "pkg/alpha.py" in result["patch"]
        assert "cmd/beta.go" in result["patch"]
        assert "svc/pkg/alpha.py" not in result["patch"]
    finally:
        sandbox.cleanup()


# ---------------------------------------------------------------- 语言提示
def test_rel_worktree_labels_build_dir_from_worktree_root(tmp_path):
    """构建目录标签相对 worktree 根：根目录显示 '.'，子目录显示相对路径。

    worktree 以 run_id 命名，直接取目录名会把运行期哈希当成仓库子目录。
    """
    root = tmp_path / "repo"
    root.mkdir()
    ctx = SimpleNamespace(sandbox=SimpleNamespace(worktree=root))
    assert rel_worktree(ctx, root) == "."
    sub = root / "echo"
    sub.mkdir()
    assert rel_worktree(ctx, sub) == "echo"


def test_plan_prompt_lists_language_runners():
    from repopilot.agent.prompts import plan_prompt

    prompt = plan_prompt(
        "修复", "ctx", "", ["pkg/app.py", "cmd/main.go"],
        {"python": ["pkg/app.py"], "go": ["cmd/main.go"]},
        ["Python: 测试 runner=pytest，构建目录=.", "Go: 测试 runner=go，构建目录=cmd"])
    assert "## 语言与测试" in prompt
    assert "Python: 测试 runner=pytest" in prompt
    assert "Go: 测试 runner=go" in prompt


def test_reflect_prompt_carries_language_conventions():
    from repopilot.agent.prompts import reflect_prompt

    prompt = reflect_prompt("修复失败用例", "Tests run: 1, Failures: 1", {"steps": []},
                            actions=[], observations=[], prev_notes=[],
                            apply_error="", languages=["java", "java", "go"])
    assert "## 语言约定" in prompt
    assert "Java" in prompt and "Go" in prompt
    assert prompt.count("目标语言 Java") == 1

    plain = reflect_prompt("修复失败用例", "", {"steps": []}, actions=[],
                           observations=[], prev_notes=[], apply_error="")
    assert "## 语言约定" not in plain


# ---------------------------------------------------------------- 团队语言分派
def test_language_coder_delegates_each_step_to_sub_agent():
    class FakeLLM:
        def __init__(self) -> None:
            self.prompts: list[str] = []

        def json(self, prompt: str, system: str = "") -> dict:
            self.prompts.append(prompt)
            current = prompt.split("本步骤意图: ", 1)[1]
            path = "pkg/beta.py" if current.startswith("create beta") else "pkg/alpha.py"
            return {"tool": "create_file",
                    "args": {"path": path, "content": "VALUE = 1\n"}}

    class FakeRuntime:
        def __init__(self) -> None:
            self.llm = FakeLLM()
            self.events: list[tuple[str, dict]] = []

        def emit(self, type_: str, **payload) -> None:
            self.events.append((type_, payload))

        def _budget_exceeded(self, state) -> None:
            return None

        def _charge(self, state, text: str = "") -> int:
            return int(state.get("tokens", 0)) + 100

    runtime = FakeRuntime()
    team = TeamAgent(runtime)
    steps = [
        {"id": 1, "file": "pkg/alpha.py", "lang": "python", "intent": "create alpha"},
        {"id": 2, "file": "pkg/beta.py", "lang": "python", "intent": "create beta"},
    ]
    state = {"issue": "补齐两个模块", "plan": {"steps": steps}, "scratchpad": [],
             "notes": [], "step_idx": 0, "steps": 0, "tokens": 0,
             "no_patch_streak": 0, "run_id": "team01"}

    result = team._language_coder(SimpleNamespace(), state, "python", steps,
                                  "pkg/alpha.py", 0, 0)

    assert [a["args"]["path"] for a in result["actions"]] == ["pkg/alpha.py", "pkg/beta.py"]
    assert len(runtime.llm.prompts) == 2
    handoffs = [p for t, p in runtime.events
                if t == "handoff" and p.get("role") == "step_coder"]
    assert [h["file"] for h in handoffs] == ["pkg/alpha.py", "pkg/beta.py"]
    assert result["steps"] >= 2


def test_team_groups_plan_by_language():
    state = {
        "candidates": [{"file": "pkg/app.py"}, {"file": "cmd/main.go"}],
        "language_groups": {"python": ["pkg/app.py"], "go": ["cmd/main.go"]},
        "plan": {"steps": [
            {"id": 1, "file": "pkg/app.py", "lang": "python"},
            {"id": 2, "file": "cmd/main.go", "lang": "go"},
        ]},
    }
    plan = TeamAgent(None)._language_plan(state)
    by_lang = {lang: (files, steps) for lang, files, steps in plan}
    assert by_lang["python"][0] == ["pkg/app.py"]
    assert [s["file"] for s in by_lang["python"][1]] == ["pkg/app.py"]
    assert by_lang["go"][0] == ["cmd/main.go"]
    assert [s["file"] for s in by_lang["go"][1]] == ["cmd/main.go"]


# ---------------------------------------------------------------- 容器环境
def test_docker_sandbox_gives_jvm_tools_writable_home(tmp_path, monkeypatch):
    """只读根文件系统下，Gradle 与 Maven 的缓存必须落在可写挂载点。

    JVM 的 user.home 来自 passwd，HOME 环境变量对 Gradle 无效；
    缺少显式缓存目录时，gradle test 会尝试写 /root/.gradle 并失败。
    """
    from repopilot.sandbox import base as sandbox_base

    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    settings = Settings.load(str(repo), str(tmp_path / "data"))
    settings.sandbox = "docker"
    box = DockerSandbox(settings, "dockerjvm01")
    seen: dict[str, object] = {}

    def fake_run(args, cwd, env, timeout, search_cwd=True):
        seen["args"] = list(args)
        seen["search_cwd"] = search_cwd
        return RunResult(0, "ok", "")

    monkeypatch.setattr(sandbox_base, "_run_killable", fake_run)
    box.run(["gradle", "test"])
    args = seen["args"]
    assert "GRADLE_USER_HOME=/tmp/repopilot/.gradle" in args
    assert any(str(a).startswith("MAVEN_OPTS=-Duser.home=/tmp/repopilot") for a in args)
    assert seen["search_cwd"] is False
