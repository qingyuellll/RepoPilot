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

    sb = WorktreeSandbox(demo_settings, run_id="regress-diff-01")
    try:
        sb.setup()
        (sb.worktree / "pkg" / "new_module.py").write_text(
            "def brand_new():\n    return 42\n", encoding="utf-8")
        patch = sb.diff()
        assert "b/pkg/new_module.py" in patch
        assert "+def brand_new():" in patch
    finally:
        sb.cleanup()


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
