"""本轮审计修复的回归：计费、上下文外置、记忆强度、Go 包目标、补丁路径、技能、SSE、评测判定。"""
from __future__ import annotations

import dataclasses
import os
import sqlite3
import threading
import time
from types import SimpleNamespace

import pytest

from repopilot.agent.llm import ScriptedLLM
from repopilot.agent.nodes import AgentRuntime
from repopilot.config import Settings
from repopilot.eval.runner import eval_strategy
from repopilot.indexer.builder import IndexBuilder
from repopilot.indexer.store import Store
from repopilot.memory.memorybank import MemoryBank
from repopilot.retriever.api import Retriever
from repopilot.tools.registry import ToolContext
from repopilot.tools.testcmd import resolve_test_command
from repopilot.trace import Tracer, read_trace
from repopilot.verification import diff_paths


def test_charge_consumes_llm_usage_once():
    """同一次 LLM 调用的 usage 只结算一次，后续节点按自身文本估算。"""
    from repopilot.textutil import est_tokens

    rt = AgentRuntime.__new__(AgentRuntime)
    rt.llm = ScriptedLLM({"hello": "world"})
    rt.llm.text("hello")
    used = rt.llm.last_tokens
    assert used > 0
    assert rt._charge({"tokens": 10}, "fallback") == 10 + used
    assert rt._charge({"tokens": 10}, "fallback") == 10 + est_tokens("fallback")


def test_plan_clears_context_after_use():
    rt = AgentRuntime.__new__(AgentRuntime)
    rt.llm = ScriptedLLM()
    rt.tracer = None
    rt.runner = None
    out = rt.plan({"issue": "x", "strategy": "react", "candidates": [],
                   "_context": "big context", "_memory_block": "mem"})
    assert out["_context"] == "" and out["_memory_block"] == ""


def test_memory_boost_uses_strength_not_decayed_retention(store):
    bank = MemoryBank(store, half_life_h=1)
    mid = bank.write("审计回归：很久以前的记忆条目", kind="episode")
    conn = sqlite3.connect(store.db_path)
    try:
        conn.execute("UPDATE memories SET last_access=?, strength=1.0 WHERE id=?",
                     (time.time() - 24 * 3600, mid))
        conn.commit()
    finally:
        conn.close()
    hits = bank.recall("审计回归 很久以前", k=3, reinforce=True)
    assert any(h.id == mid for h in hits)
    row = next(r for r in store.list_memories(limit=200) if r["id"] == mid)
    assert row["strength"] > 1.0, "召回增强以 strength 为基准，衰减后的 retention 不参与写回"


def test_go_package_directory_target(tmp_path):
    (tmp_path / "go.mod").write_text("module demo\n", encoding="utf-8")
    (tmp_path / "svc").mkdir()
    (tmp_path / "svc" / "svc_test.go").write_text("package svc\n", encoding="utf-8")
    ctx = SimpleNamespace(
        worktree=tmp_path,
        sandbox=SimpleNamespace(worktree=tmp_path, repo_dir=tmp_path, kind="subprocess"),
        settings=Settings.load(tmp_path, tmp_path / ".data"),
    )
    tc = resolve_test_command(ctx, "svc")
    assert tc.runner == "go"
    assert tc.argv[-1] == "./svc", tc.argv
    named = resolve_test_command(ctx, "TestCheckout")
    assert named.argv[-1] == "./..." and "-run" in named.argv, named.argv


def test_diff_paths_normalizes_and_dedupes():
    patch = (
        "diff --git a/pkg/a.py b/pkg/a.py\n"
        "--- a/pkg/a.py\n"
        "+++ b/pkg/a.py\n"
        "--- /dev/null\n"
        "+++ b/pkg/new.py\n"
        "rename from pkg/old.py\n"
        "rename to pkg/new_name.py\n"
    )
    assert diff_paths(patch) == ["pkg/a.py", "pkg/new.py", "pkg/old.py", "pkg/new_name.py"]


def test_skill_locate_issue_reports_impact(built_index, store):
    from repopilot.tools import registry as tools_reg

    issue = "test_discount_100_at_20 失败：apply_discount(100, 20) 返回 1980.0，期望 80.0"
    rt = Retriever(built_index, store=store)
    ctx = ToolContext(settings=built_index, store=store, graph=rt.graph, sandbox=None,
                      retriever=rt, worktree=built_index.repo_root)
    out = tools_reg.TOOLS["skill_locate_issue"](ctx, query=issue)
    assert "[影响面]" in out, out[:500]
    assert "pkg/calc.py" in out


def test_sse_resumes_from_last_event_id(built_index):
    from fastapi.testclient import TestClient

    from repopilot.api.main import create_app
    from repopilot.indexer.store import Store

    settings = dataclasses.replace(built_index, api_token="")
    client = TestClient(create_app(settings))
    store = Store(settings.db_path)
    try:
        run_id = "sse-resume-01"
        store.create_run(run_id, str(settings.repo_root), "issue", "tests/")
        store.add_event(run_id, "stage", {"n": 1})
        store.add_event(run_id, "stage", {"n": 2})
        store.update_run(run_id, status="failed")
    finally:
        store.close()
    body = client.get(f"/api/runs/{run_id}/events", headers={"Last-Event-ID": "1"}).text
    assert '"seq": 2' in body
    assert '"seq": 1' not in body


def test_eval_strategy_counts_only_ok_status(built_index, monkeypatch):
    from repopilot.agent.graph import AgentRunner

    for status, expected in (("no_change", 0.0), ("ok", 1.0)):
        def fake_run(self, *args, _status=status, **kwargs):
            return "run", {"status": _status, "last_test_ok": True, "candidates": [],
                           "tokens": 0, "steps": 0}

        monkeypatch.setattr(AgentRunner, "run", fake_run)
        out = eval_strategy(built_index, [{"id": "c1", "issue": "x", "gold_files": ["pkg/calc.py"]}],
                            "react", limit=1)
        assert out["pass@1"] == expected, (status, out)


def test_tracer_use_trace_writes_same_file(tmp_path):
    tracer = Tracer(tmp_path)
    tid = tracer.new_trace()
    tracer.use_trace(tid)
    with tracer.span("resume.step"):
        pass
    names = {s["name"] for s in read_trace(tmp_path / f"{tid}.jsonl")}
    assert "resume.step" in names


class _FakeResponse:
    def __init__(self, payload: dict) -> None:
        self.status_code = 200
        self.text = ""
        self._payload = payload

    def json(self) -> dict:
        return self._payload


class _FakeEmbedClient:
    def __init__(self, dim: int) -> None:
        self.dim = dim
        self.bodies: list[dict] = []

    def post(self, url, headers=None, json=None):
        self.bodies.append(json)
        data = [{"embedding": [1.0] + [0.0] * (self.dim - 1)} for _ in json["input"]]
        return _FakeResponse({"data": data})


def test_openai_embedder_uses_configured_dimension():
    from repopilot.indexer.embed import OpenAIEmbedder

    embedder = OpenAIEmbedder("text-embedding-3-small", "k", dim=64)
    embedder._client = _FakeEmbedClient(64)
    mat = embedder.embed(["a", "b"])
    assert mat.shape == (2, 64)
    assert embedder._client.bodies[0]["dimensions"] == 64
    assert embedder.signature == "openai:text-embedding-3-small:64"


def test_openai_embedder_rejects_dimension_mismatch():
    from repopilot.indexer.embed import OpenAIEmbedder

    embedder = OpenAIEmbedder("custom-embed", "k", dim=256)
    embedder._client = _FakeEmbedClient(384)
    with pytest.raises(RuntimeError, match="384"):
        embedder.embed(["a"])


def test_full_rebuild_batches_embeddings(tmp_path):
    import numpy as np

    class _CountingEmbedder:
        def __init__(self) -> None:
            self.dim = 4
            self.name = "counting"
            self.signature = "counting-4"
            self.calls: list[int] = []

        def embed(self, texts: list[str]):
            self.calls.append(len(texts))
            mat = np.zeros((len(texts), self.dim), dtype=np.float32)
            mat[:, 0] = 1.0
            return mat

    repo = tmp_path / "repo"
    repo.mkdir()
    for i in range(12):
        (repo / f"m{i}.py").write_text(f"def f{i}():\n    return {i}\n", encoding="utf-8")
    settings = Settings.load(repo, tmp_path / "data")
    embedder = _CountingEmbedder()
    rep = IndexBuilder(settings, embedder=embedder).full_rebuild()
    assert rep.chunks >= 12
    assert embedder.calls == [rep.chunks]
    assert rep.vectors == rep.chunks


def test_ensure_index_noop_after_build(built_index):
    builder = IndexBuilder(built_index)
    before = builder.store.get_meta("index_version")
    rep = builder.ensure_index()
    assert rep.mode == "noop"
    assert builder.store.get_meta("index_version") == before


def test_schema_v2_migrates_and_drops_unused_is_test(tmp_path):
    db = tmp_path / "legacy.db"
    conn = sqlite3.connect(db)
    try:
        conn.executescript(
            "CREATE TABLE files (path TEXT PRIMARY KEY, sha1 TEXT NOT NULL, mtime REAL, "
            "size INTEGER, is_test INTEGER DEFAULT 0, lang TEXT DEFAULT 'python');"
            "INSERT INTO files VALUES('pkg/a.py','sha',1.0,10,1,'python');"
            "PRAGMA user_version=2;")
        conn.commit()
    finally:
        conn.close()
    store = Store(db)
    try:
        row = store.file_rows()["pkg/a.py"]
        assert row["lang"] == "python"
        assert "is_test" not in row.keys()
    finally:
        store.close()


def test_user_env_can_enable_repo_env_trust(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / ".env").write_text("REPOPILOT_LLM_MODEL=from-repo-env\n", encoding="utf-8")
    user_env = tmp_path / "user.env"
    user_env.write_text("REPOPILOT_TRUST_REPO_ENV=1\n", encoding="utf-8")
    monkeypatch.setenv("REPOPILOT_ENV_FILE", str(user_env))
    for key in ("REPOPILOT_TRUST_REPO_ENV", "REPOPILOT_LLM_MODEL"):
        monkeypatch.delenv(key, raising=False)
    try:
        settings = Settings.load(repo, tmp_path / "data")
        assert settings.trust_repo_env is True
        assert settings.llm_model == "from-repo-env"
    finally:
        os.environ.pop("REPOPILOT_TRUST_REPO_ENV", None)
        os.environ.pop("REPOPILOT_LLM_MODEL", None)


def test_app_root_env_is_trusted_source(tmp_path, monkeypatch):
    import repopilot.config as config_mod

    repo = tmp_path / "repo"
    repo.mkdir()
    app_dir = tmp_path / "app"
    app_dir.mkdir()
    (app_dir / "pyproject.toml").write_text("[project]\nname='x'\n", encoding="utf-8")
    (app_dir / ".env").write_text("REPOPILOT_LLM_MODEL=from-app-env\n", encoding="utf-8")
    monkeypatch.delenv("REPOPILOT_ENV_FILE", raising=False)
    monkeypatch.setattr(config_mod, "_APP_ROOT", app_dir)
    monkeypatch.setenv("APPDATA", str(tmp_path / "appdata"))
    monkeypatch.delenv("REPOPILOT_LLM_MODEL", raising=False)
    try:
        settings = Settings.load(repo, tmp_path / "data")
        assert settings.llm_model == "from-app-env"
    finally:
        os.environ.pop("REPOPILOT_LLM_MODEL", None)


def test_neo4j_settings_validation(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()
    monkeypatch.setenv("REPOPILOT_ENV_FILE", str(tmp_path / "missing.env"))
    monkeypatch.setenv("REPOPILOT_GRAPH_BACKEND", "neo4j")
    for key in ("NEO4J_URI", "NEO4J_USER", "NEO4J_PASSWORD"):
        monkeypatch.delenv(key, raising=False)
    with pytest.raises(ValueError, match="NEO4J_URI"):
        Settings.load(repo, tmp_path / "data")
    monkeypatch.setenv("NEO4J_URI", "bolt://localhost:7687")
    monkeypatch.setenv("NEO4J_USER", "neo4j")
    monkeypatch.setenv("NEO4J_PASSWORD", "secret")
    settings = Settings.load(repo, tmp_path / "data")
    assert settings.graph_backend == "neo4j"
    assert settings.neo4j_password == "secret"


def test_transition_run_is_atomic(tmp_path):
    store = Store(tmp_path / "runs.db")
    try:
        assert store.create_run("race-run-01", "/repo", "issue", "")
        store.update_run("race-run-01", status="waiting_approval")
        assert store.transition_run("race-run-01", "waiting_approval", "running") is True
        assert store.transition_run("race-run-01", "waiting_approval", "running") is False
    finally:
        store.close()


def test_approve_is_atomic_under_concurrency(built_index, monkeypatch):
    from fastapi.testclient import TestClient

    from repopilot.agent.graph import AgentRunner
    from repopilot.api.main import create_app

    settings = dataclasses.replace(built_index, api_token="")
    client = TestClient(create_app(settings))
    started = threading.Event()
    release = threading.Event()
    done = threading.Event()

    def fake_resume(self, run_id, *, claimed=False):
        assert claimed is True
        started.set()
        release.wait(5)
        self.store.update_run(run_id, status="failed")
        done.set()
        return run_id, {"status": "failed"}

    monkeypatch.setattr(AgentRunner, "resume", fake_resume)
    store = Store(settings.db_path)
    try:
        run_id = "approve-race-01"
        store.create_run(run_id, str(settings.repo_root), "issue", "tests/")
        store.update_run(run_id, status="waiting_approval")
    finally:
        store.close()
    first = client.post(f"/api/runs/{run_id}/approve")
    assert first.status_code == 200, first.text
    assert started.wait(5)
    second = client.post(f"/api/runs/{run_id}/approve")
    assert second.status_code == 409
    release.set()
    assert done.wait(5)
