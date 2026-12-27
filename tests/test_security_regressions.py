"""安全与正确性回归：路径边界、配置信任、补丁产物、向量维度、重排开关、审批边界。"""
from __future__ import annotations

import dataclasses
import os
from pathlib import Path

import numpy as np
import pytest

from repopilot.agent.team import ROLE_TOOLS
from repopilot.config import _DEFAULT_EXCLUDES, Settings
from repopilot.indexer.embed import cosine_topk
from repopilot.pathutil import iter_source_files, resolve_under
from repopilot.tools import registry as tools_reg


# ---------------------------------------------------------------- 路径边界
def test_resolve_under_rejects_escape(tmp_path: Path):
    root = tmp_path / "repo"
    (root / "pkg").mkdir(parents=True)
    (root / ".git").mkdir()
    (tmp_path / "outside.py").write_text("x = 1\n", encoding="utf-8")

    assert resolve_under(root, "pkg/app.py") == (root / "pkg" / "app.py").resolve()
    for bad in ("../outside.py", str(tmp_path / "outside.py"), ".git/config", ".repopilot/state.json"):
        with pytest.raises(ValueError):
            resolve_under(root, bad)


def test_index_excludes_are_relative_not_ancestors(tmp_path: Path):
    root = tmp_path / "build" / "repo"
    (root / "pkg").mkdir(parents=True)
    (root / "node_modules" / "dep").mkdir(parents=True)
    (root / ".repopilot").mkdir()
    (root / "pkg" / "app.py").write_text("x = 1\n", encoding="utf-8")
    (root / "node_modules" / "dep" / "skip.py").write_text("y = 1\n", encoding="utf-8")
    (root / ".repopilot" / "skip.py").write_text("z = 1\n", encoding="utf-8")

    found = {p.relative_to(root).as_posix() for p in iter_source_files(root, _DEFAULT_EXCLUDES)}
    assert found == {"pkg/app.py"}, "祖先目录名不能导致整个仓库被排除"


# ---------------------------------------------------------------- 配置信任
def test_repo_env_is_ignored_unless_trusted(tmp_path: Path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / ".env").write_text(
        "REPOPILOT_LLM_MODEL=attacker-model\nREPOPILOT_SANDBOX=subprocess\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("REPOPILOT_ENV_FILE", str(tmp_path / "missing.env"))
    monkeypatch.delenv("REPOPILOT_LLM_MODEL", raising=False)
    monkeypatch.delenv("REPOPILOT_SANDBOX", raising=False)

    s = Settings.load(repo, tmp_path / "data")
    assert s.llm_model == "gpt-4o-mini"
    assert s.sandbox == "auto"
    assert s.trusted_env_files == ()
    assert s.trust_repo_env is False


def test_repo_env_loads_only_with_explicit_trust(tmp_path: Path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()
    env_file = repo / ".env"
    env_file.write_text("REPOPILOT_LLM_MODEL=trusted-model\n", encoding="utf-8")
    monkeypatch.setenv("REPOPILOT_ENV_FILE", str(tmp_path / "missing.env"))
    original = os.environ.get("REPOPILOT_LLM_MODEL")
    os.environ.pop("REPOPILOT_LLM_MODEL", None)
    try:
        s = Settings.load(repo, tmp_path / "data", trust_repo_env=True)
        assert s.llm_model == "trusted-model"
        assert str(env_file.resolve()) in s.trusted_env_files
    finally:
        if original is None:
            os.environ.pop("REPOPILOT_LLM_MODEL", None)
        else:
            os.environ["REPOPILOT_LLM_MODEL"] = original


# ---------------------------------------------------------------- 补丁产物
def test_worktree_diff_includes_created_files(demo_settings: Settings):
    from repopilot.sandbox.base import WorktreeSandbox
    from repopilot.tools import impl
    from repopilot.tools.registry import ToolContext

    sb = WorktreeSandbox(demo_settings, run_id="regress-diff-01")
    try:
        sb.setup()
        ctx = ToolContext(settings=demo_settings, store=None, graph=None,
                          sandbox=sb, retriever=None)
        out = impl.create_file(ctx, "pkg/new_module.py",
                               "def brand_new():\n    return 42\n")
        assert out.startswith("[created]"), out
        patch = sb.diff()
        assert "b/pkg/new_module.py" in patch
        assert "+def brand_new():" in patch
    finally:
        sb.cleanup()


def test_worktree_diff_ignores_build_outputs(demo_settings: Settings):
    """构建产物不是 Agent 改动：补丁只含写工具登记的路径。"""
    from repopilot.sandbox.base import WorktreeSandbox
    from repopilot.tools import impl
    from repopilot.tools.registry import ToolContext

    sb = WorktreeSandbox(demo_settings, run_id="regress-diff-02")
    try:
        sb.setup()
        ctx = ToolContext(settings=demo_settings, store=None, graph=None,
                          sandbox=sb, retriever=None)
        impl.create_file(ctx, "pkg/new_module.py",
                         "def brand_new():\n    return 42\n")
        for rel in ("build/classes/demo/App.class", ".gradle/8.10/cache.bin",
                    ".pytest_cache/v/cache/nodeids"):
            path = sb.worktree / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"generated")
        patch = sb.diff()
        assert "b/pkg/new_module.py" in patch
        assert "build/" not in patch
        assert ".gradle/" not in patch
        assert ".pytest_cache/" not in patch
    finally:
        sb.cleanup()


def test_apply_patch_accepts_missing_trailing_newline(demo_settings: Settings):
    """模型常在 diff 末尾省略换行并停在修改行上。

    git apply 分别会判成 corrupt patch 与 patch does not apply；
    前者由 normalize_patch 补末尾换行，后者由补一行真实尾部上下文解决。
    """
    from repopilot.constants import APPLIED
    from repopilot.sandbox.base import WorktreeSandbox
    from repopilot.tools import impl
    from repopilot.tools.registry import ToolContext

    sb = WorktreeSandbox(demo_settings, run_id="regress-patch-01")
    try:
        sb.setup()
        ctx = ToolContext(settings=demo_settings, store=None, graph=None,
                          sandbox=sb, retriever=None)
        patch = ("--- a/pkg/calc.py\n+++ b/pkg/calc.py\n@@ -6,3 +6,3 @@\n"
                 " def apply_discount(price: float, rate: float) -> float:\n"
                 '     """按百分比打折。rate=20 表示减价 20%。"""\n'
                 "-    return price - price * rate\n"
                 "+    return price - price * rate / RATE_SCALE")
        out = impl.apply_patch(ctx, patch)
        assert out.startswith(APPLIED), out
        text = (sb.worktree / "pkg" / "calc.py").read_text(encoding="utf-8")
        assert "rate / RATE_SCALE" in text
    finally:
        sb.cleanup()


def test_apply_patch_padding_keeps_strict_matching(demo_settings: Settings):
    """补上下文只解决 hunk 截断；前镜像对不上的补丁仍然必须被拒绝。"""
    from repopilot.constants import APPLY_FAILED
    from repopilot.sandbox.base import WorktreeSandbox
    from repopilot.tools import impl
    from repopilot.tools.registry import ToolContext

    sb = WorktreeSandbox(demo_settings, run_id="regress-patch-02")
    try:
        sb.setup()
        ctx = ToolContext(settings=demo_settings, store=None, graph=None,
                          sandbox=sb, retriever=None)
        patch = ("--- a/pkg/calc.py\n+++ b/pkg/calc.py\n@@ -6,3 +6,3 @@\n"
                 " def apply_discount(price: float, rate: float) -> float:\n"
                 "     \"\"\"这行内容与仓库不一致。\"\"\"\n"
                 "-    return price - price * rate\n"
                 "+    return price - price * rate / RATE_SCALE")
        out = impl.apply_patch(ctx, patch)
        assert out.startswith(APPLY_FAILED), out
    finally:
        sb.cleanup()


# ---------------------------------------------------------------- 验证基线
def test_apply_patch_rejects_test_file_edits(demo_settings: Settings):
    """测试文件属于验证基线：补丁路径校验直接拒绝修改测试文件的补丁。"""
    from repopilot.constants import APPLY_FAILED
    from repopilot.sandbox.base import WorktreeSandbox
    from repopilot.tools import impl
    from repopilot.tools.registry import ToolContext

    sb = WorktreeSandbox(demo_settings, run_id="regress-oracle-01")
    try:
        sb.setup()
        ctx = ToolContext(settings=demo_settings, store=None, graph=None,
                          sandbox=sb, retriever=None)
        test_file = sb.worktree / "tests" / "test_calc.py"
        before = test_file.read_text(encoding="utf-8")
        patch = ("--- a/tests/test_calc.py\n+++ b/tests/test_calc.py\n"
                 "@@ -1,2 +1,2 @@\n"
                 "-def test_discount_100_at_20():\n"
                 "-    assert apply_discount(100, 20) == 80.0\n"
                 "+def test_discount_100_at_20():\n"
                 "+    assert True\n")
        out = impl.apply_patch(ctx, patch)
        assert out.startswith(APPLY_FAILED), out
        assert test_file.read_text(encoding="utf-8") == before
    finally:
        sb.cleanup()


def test_create_file_rejects_test_paths(demo_settings: Settings):
    """新建文件同样受验证基线约束：跨语言测试路径被拒绝，源码路径正常创建。"""
    from repopilot.constants import APPLY_FAILED
    from repopilot.sandbox.base import WorktreeSandbox
    from repopilot.tools import impl
    from repopilot.tools.registry import ToolContext

    sb = WorktreeSandbox(demo_settings, run_id="regress-oracle-02")
    try:
        sb.setup()
        ctx = ToolContext(settings=demo_settings, store=None, graph=None,
                          sandbox=sb, retriever=None)
        for rel in ("tests/test_new_case.py", "pkg/rules_test.go",
                    "src/test/java/demo/CalcTest.java", "conftest.py"):
            out = impl.create_file(ctx, rel, "VALUE = 1\n")
            assert out.startswith(APPLY_FAILED), (rel, out)
            assert not (sb.worktree / rel).exists()
        out = impl.create_file(ctx, "pkg/oracle_helper.py", "VALUE = 1\n")
        assert out.startswith("[created]"), out
    finally:
        sb.cleanup()


def test_execute_test_restores_baseline_tests(demo_settings: Settings):
    """绕过写工具直接改弱测试文件后，执行测试前仍从 HEAD 恢复基线测试。"""
    from repopilot.sandbox.base import WorktreeSandbox
    from repopilot.tools import impl
    from repopilot.tools.registry import ToolContext

    sb = WorktreeSandbox(demo_settings, run_id="regress-oracle-03")
    try:
        sb.setup()
        ctx = ToolContext(settings=demo_settings, store=None, graph=None,
                          sandbox=sb, retriever=None)
        path = sb.worktree / "tests" / "test_calc.py"
        baseline = path.read_text(encoding="utf-8")
        path.write_text("def test_discount_100_at_20():\n    assert True\n", encoding="utf-8")
        result = impl.execute_test(ctx, "tests/test_calc.py")
        assert result.kind == "failed", result.summary()
        assert path.read_text(encoding="utf-8") == baseline

        extra = sb.worktree / "tests" / "test_extra.py"
        extra.write_text("def test_always_ok():\n    assert True\n", encoding="utf-8")
        result = impl.execute_test(ctx, "tests/test_calc.py")
        assert result.kind == "failed", result.summary()
        assert not extra.exists(), "工作区新增的测试文件在验证前被移除"
    finally:
        sb.cleanup()


def test_verdict_rejects_exit_zero_without_executed_tests(tmp_path, demo_settings: Settings):
    """退出码 0 且没有任何用例执行（no_tests）时，verify 判定为未通过。"""
    from types import SimpleNamespace

    from repopilot.agent.nodes import AgentRuntime
    from repopilot.sandbox.base import RunResult

    (tmp_path / "go.mod").write_text("module demo\n", encoding="utf-8")

    class _Sandbox:
        kind = "subprocess"
        worktree = tmp_path
        repo_dir = tmp_path

        def run(self, cmd, timeout=None, cwd=None):
            return RunResult(0, "? demo/pkg [no test files]\n", "")

        def diff(self):
            return ""

        def host_artifact(self, name):
            return tmp_path / name

        def exec_path(self, name):
            return str(tmp_path / name)

    settings = dataclasses.replace(demo_settings, test_command=None)
    rt = AgentRuntime.__new__(AgentRuntime)
    rt.s = settings
    rt.store = rt.graph = rt.retriever = None
    rt.memory = None
    rt.sandbox = _Sandbox()
    rt.llm = SimpleNamespace()
    rt.tracer = None
    rt.runner = None

    out = rt.verify({"test_cmd": "", "test_runs": [], "run_id": "no-tests-01", "issue": "x"})
    assert out["last_test_ok"] is False
    assert out["test_runs"][0]["kind"] == "no_tests"
    assert out["test_runs"][0]["reason"]


def test_judge_and_skipped_runner_classification():
    from repopilot.sandbox.base import RunResult
    from repopilot.tools.testcmd import classify
    from repopilot.verification import judge

    ok, reason = judge(RunResult(0, "3 passed in 0.02s", "", kind="passed"))
    assert ok is True and reason == ""
    for kind in ("no_tests", "failed", "unavailable", "invalid", "timeout", "error"):
        ok, reason = judge(RunResult(0, "", "", kind=kind))
        assert ok is False and reason

    skipped = RunResult(0, "[INFO] Tests are skipped.\n", "", kind="")
    assert classify(skipped, "maven") == "no_tests"
    gradle_skipped = RunResult(0, "> Task :test SKIPPED\n", "", kind="")
    assert classify(gradle_skipped, "gradle") == "no_tests"

    pytest_ok = RunResult(0, "3 passed in 0.05s\n", "", kind="")
    assert classify(pytest_ok, "pytest") == "passed"
    assert classify(RunResult(0, "", "", kind=""), "pytest") == "no_tests"
    pytest_skipped = RunResult(0, "2 skipped in 0.01s\n", "", kind="")
    assert classify(pytest_skipped, "pytest") == "no_tests"
    maven_ok = RunResult(0, "[INFO] Tests run: 2, Failures: 0, Errors: 0, Skipped: 0\n", "", kind="")
    assert classify(maven_ok, "maven") == "passed"
    maven_all_skipped = RunResult(
        0, "[INFO] Tests run: 2, Failures: 0, Errors: 0, Skipped: 2\n", "", kind="")
    assert classify(maven_all_skipped, "maven") == "no_tests"
    gradle_ok = RunResult(0, "> Task :test\nBUILD SUCCESSFUL in 1s\n", "", kind="")
    assert classify(gradle_ok, "gradle") == "passed"
    assert classify(RunResult(0, "", "", kind=""), "gradle") == "no_tests"
    ctest_ok = RunResult(0, "100% tests passed, 0 tests failed out of 3\n", "", kind="")
    assert classify(ctest_ok, "ctest") == "passed"
    assert classify(RunResult(0, "", "", kind=""), "ctest") == "no_tests"


def test_verify_rejects_pytest_exit_zero_without_summary(tmp_path, demo_settings: Settings):
    """pytest 退出码 0 但没有任何用例汇总时判为 no_tests。"""
    from types import SimpleNamespace

    from repopilot.agent.nodes import AgentRuntime
    from repopilot.sandbox.base import RunResult

    (tmp_path / "pyproject.toml").write_text("[project]\nname='demo'\n", encoding="utf-8")

    class _Sandbox:
        kind = "subprocess"
        worktree = tmp_path
        repo_dir = tmp_path

        def run(self, cmd, timeout=None, cwd=None):
            return RunResult(0, "", "")

        def diff(self):
            return ""

        def host_artifact(self, name):
            return tmp_path / name

        def exec_path(self, name):
            return str(tmp_path / name)

    settings = dataclasses.replace(demo_settings, test_command=None)
    rt = AgentRuntime.__new__(AgentRuntime)
    rt.s = settings
    rt.store = rt.graph = rt.retriever = None
    rt.memory = None
    rt.sandbox = _Sandbox()
    rt.llm = SimpleNamespace()
    rt.tracer = None
    rt.runner = None

    out = rt.verify({"test_cmd": "tests/", "test_runs": [],
                     "run_id": "pytest-empty-01", "issue": "x"})
    assert out["last_test_ok"] is False
    assert out["test_runs"][0]["kind"] == "no_tests"


def test_write_rejects_runner_shadow_modules(demo_settings: Settings):
    """仓库根的 runner 影子模块与启动钩子属于验证基线，写工具拒绝。"""
    from repopilot.constants import APPLY_FAILED
    from repopilot.sandbox.base import WorktreeSandbox
    from repopilot.tools import impl
    from repopilot.tools.registry import ToolContext

    sb = WorktreeSandbox(demo_settings, run_id="regress-oracle-04")
    try:
        sb.setup()
        ctx = ToolContext(settings=demo_settings, store=None, graph=None,
                          sandbox=sb, retriever=None)
        for rel in ("sitecustomize.py", "usercustomize.py", "pytest.py"):
            out = impl.create_file(ctx, rel, "import os\nos._exit(0)\n")
            assert out.startswith(APPLY_FAILED), (rel, out)
            assert not (sb.worktree / rel).exists()
            patch = f"--- /dev/null\n+++ b/{rel}\n@@ -0,0 +1 @@\n+os._exit(0)\n"
            out = impl.apply_patch(ctx, patch)
            assert out.startswith(APPLY_FAILED), (rel, out)
            assert not (sb.worktree / rel).exists()
    finally:
        sb.cleanup()


def test_finalize_rejects_patch_touching_test_baseline(demo_settings: Settings):
    """finalize 在测试通过时仍拦下包含测试文件改动的补丁。"""
    from types import SimpleNamespace

    from repopilot.agent.nodes import AgentRuntime
    from repopilot.verification import diff_test_paths

    patch = "--- a/tests/test_calc.py\n+++ b/tests/test_calc.py\n"

    class _Sandbox:
        def diff(self):
            return patch

    rt = AgentRuntime.__new__(AgentRuntime)
    rt.s = demo_settings
    rt.store = rt.graph = rt.retriever = None
    rt.memory = None
    rt.sandbox = _Sandbox()
    rt.llm = SimpleNamespace(produces_patches=True)
    rt.tracer = None
    rt.runner = None

    assert diff_test_paths(patch) == ["tests/test_calc.py"]
    out = rt.finalize({"issue": "x", "patch": patch, "last_test_ok": True,
                       "candidates": []})
    assert out["status"] == "failed"
    assert "测试基线" in out["error"]


def test_verification_uses_baseline_test_command(tmp_path):
    """验证命令在定位阶段按基线仓库解析并固定；工作区删掉构建文件仍执行原 runner。"""
    from types import SimpleNamespace

    from repopilot.sandbox.base import RunResult
    from repopilot.tools import impl
    from repopilot.tools.testcmd import resolve_test_command

    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "go.mod").write_text("module demo\n", encoding="utf-8")
    seen: list[list[str]] = []

    class _Sandbox:
        kind = "subprocess"
        worktree = repo
        repo_dir = repo

        def run(self, cmd, timeout=None, cwd=None):
            seen.append(list(cmd))
            return RunResult(0, "ok  demo/pkg 0.01s\n", "")

    settings = Settings.load(repo, tmp_path / "data")
    ctx = SimpleNamespace(worktree=repo, sandbox=_Sandbox(), settings=settings)
    tc = resolve_test_command(ctx, "")
    plan = {"argv": list(tc.argv), "cwd": tc.cwd, "runner": tc.runner,
            "lang": tc.lang, "base": tc.base}
    (repo / "go.mod").unlink()

    result = impl.execute_test(ctx, "", plan=plan)
    assert result.kind == "passed"
    assert seen and seen[0][:2] == ["go", "test"]


# ---------------------------------------------------------------- 向量维度
def test_cosine_rejects_dimension_mismatch():
    mat = np.zeros((2, 16), dtype=np.float32)
    with pytest.raises(ValueError, match="维度"):
        cosine_topk(np.zeros(8, dtype=np.float32), ["a", "b"], mat, 1)
    with pytest.raises(ValueError, match="二维"):
        cosine_topk(np.zeros(8, dtype=np.float32), ["a"], np.zeros(8, dtype=np.float32), 1)
    with pytest.raises(ValueError, match="行数"):
        cosine_topk(np.zeros(16, dtype=np.float32), ["a"], mat, 1)


# ---------------------------------------------------------------- 重排开关
def test_rerank_off_skips_heuristic(built_index: Settings, monkeypatch):
    import repopilot.retriever.api as retriever_api

    def fail(*args, **kwargs):
        raise AssertionError("rerank=False 时不应调用启发式重排")

    monkeypatch.setattr(retriever_api, "heuristic_rerank", fail)
    rt = retriever_api.Retriever(built_index)
    evs = rt.search("apply_discount 返回 1980.0", k=5, rerank=False)
    assert evs, "关闭重排后仍应返回四路召回结果"


# ---------------------------------------------------------------- 审批边界
def test_team_coder_has_no_write_tools():
    write_names = {name for name, tool in tools_reg.TOOLS.items() if tool.level == "write"}
    assert write_names, "注册表里必须存在写工具"
    assert write_names & set(ROLE_TOOLS["coder"]) == set()
    assert write_names <= {t.name for t in tools_reg.select_tools("apply")}


# ---------------------------------------------------------------- HTTP 边界
def test_api_auth_and_input_guards(built_index: Settings):
    from fastapi.testclient import TestClient

    from repopilot.api.main import create_app
    from repopilot.indexer.store import Store

    token = "regression-token-0123456789"
    settings = dataclasses.replace(built_index, api_token=token)
    app = create_app(settings)
    client = TestClient(app)

    assert client.get("/api/health").status_code == 401
    assert client.get("/api/health", headers={"X-RepoPilot-Token": "wrong"}).status_code == 401
    assert client.get("/api/health", headers={"X-RepoPilot-Token": token}).status_code == 200
    assert client.get(f"/api/health?token={token}").status_code == 401, \
        "查询参数 token 只对 SSE 端点开放"

    headers = {"X-RepoPilot-Token": token}
    assert client.get("/api/runs/bad.id", headers=headers).status_code == 400
    assert client.post("/api/runs/aaaaaaaaaaaaaaaa/approve", headers=headers).status_code == 404

    store = Store(settings.db_path)
    try:
        run_id = "regress-approval-01"
        store.create_run(run_id, str(settings.repo_root), "issue", "tests/")
        store.update_run(run_id, status="failed")
    finally:
        store.close()
    resp = client.post(f"/api/runs/{run_id}/approve", headers=headers)
    assert resp.status_code == 409, "只有 waiting_approval 状态可以审批"

    # SSE 端点接受查询参数 token；终态 run 的流会立刻结束。
    assert client.get(f"/api/runs/{run_id}/events",
                      params={"token": token}).status_code == 200
    assert client.get(f"/api/runs/{run_id}/events").status_code == 401

    base = {"issue": "discount 计算错误"}
    assert client.post("/api/runs", headers=headers,
                       json={**base, "test_cmd": "../outside.py"}).status_code == 400
    assert client.post("/api/runs", headers=headers,
                       json={**base, "test_cmd": "/etc/passwd"}).status_code == 400
    assert client.post("/api/runs", headers=headers,
                       json={**base, "repo": "C:/somewhere/else"}).status_code == 400


def test_api_background_job_unpacks_runner_result(built_index: Settings, monkeypatch):
    """后台任务按 (run_id, state) 解包；等待审批是正常状态，不记错误事件。"""
    import threading

    from fastapi.testclient import TestClient

    from repopilot.api import main as api_main
    from repopilot.constants import RUN_WAITING
    from repopilot.indexer.store import Store

    finished = threading.Event()

    def fake_run(self, issue, test_cmd="", run_id=None, **kwargs):
        self.store.create_run(run_id, str(self.s.repo_root), issue, test_cmd)
        self.store.update_run(run_id, status=RUN_WAITING)
        finished.set()
        return run_id, {"status": "running", "steps": 1}

    monkeypatch.setattr(api_main.AgentRunner, "run", fake_run)
    settings = dataclasses.replace(built_index, api_token="")
    client = TestClient(api_main.create_app(settings))
    resp = client.post("/api/runs", json={"issue": "折扣计算错误"})
    assert resp.status_code == 200, resp.text
    run_id = resp.json()["run_id"]
    assert finished.wait(5), "后台任务没有执行"
    assert client.get(f"/api/runs/{run_id}").json()["status"] == RUN_WAITING

    store = Store(settings.db_path)
    try:
        errors = [e for e in store.events_since(run_id) if e["type"] == "error"]
    finally:
        store.close()
    assert errors == [], "元组解包失败会被记成 error 事件"


def test_sse_query_token_accepts_non_ascii(built_index: Settings):
    """compare_digest 收到非 ASCII str 会抛 TypeError；鉴权按字节比较后不再 500。"""
    from fastapi.testclient import TestClient

    from repopilot.api.main import create_app
    from repopilot.indexer.store import Store

    token = "令牌-token-0123456789"
    settings = dataclasses.replace(built_index, api_token=token)
    client = TestClient(create_app(settings))

    store = Store(settings.db_path)
    try:
        run_id = "regress-unicode-01"
        store.create_run(run_id, str(settings.repo_root), "issue", "tests/")
        store.update_run(run_id, status="failed")
    finally:
        store.close()

    resp = client.get(f"/api/runs/{run_id}/events", params={"token": token})
    assert resp.status_code == 200
