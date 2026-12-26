"""上传工作区：安全归档、独立索引、run 归属解析。"""
from __future__ import annotations

import dataclasses
import threading
from pathlib import Path

from repopilot.config import Settings


def test_upload_workspace_isolated_and_run_resolves(built_index: Settings,
                                                    tmp_path: Path, monkeypatch):
    from fastapi.testclient import TestClient

    from repopilot.api import main as api_main

    settings = dataclasses.replace(built_index, api_token="", data_dir=tmp_path / "data")
    app = api_main.create_app(settings)
    client = TestClient(app)

    files = [
        ("files", ("proj/pkg/app.py", b"def add(a, b):\n    return a - b\n", "text/plain")),
        ("files", ("proj/README.md", b"# demo\n", "text/plain")),
        ("files", ("proj/node_modules/dep/index.js", b"module.exports = 1\n", "text/plain")),
        ("files", ("proj/.env", b"SECRET=value\n", "text/plain")),
        ("files", ("proj/.env.production", b"SECRET=prod\n", "text/plain")),
        ("files", ("proj/.env.example", b"SECRET=\n", "text/plain")),
    ]
    resp = client.post("/api/workspaces", files=files, data={"name": "demo"})
    assert resp.status_code == 200, resp.text
    body = resp.json()
    ws_id = body["workspace"]["id"]
    assert body["workspace"]["file_count"] == 3, "缓存目录与本地密钥文件必须被跳过"
    assert body["index_error"] == ""

    repo = tmp_path / "data" / "workspaces" / ws_id / "repo"
    assert (repo / "pkg" / "app.py").is_file()
    assert (repo / "README.md").is_file()
    assert (repo / ".env.example").is_file(), "模板文件保留"
    assert not (repo / ".env").exists(), "本地密钥文件不能进入工作区"
    assert not (repo / ".env.production").exists()
    assert not (repo / "node_modules").exists()
    assert (repo / ".git").is_dir()

    listed = client.get("/api/workspaces").json()["items"]
    assert {x["id"] for x in listed} >= {ws_id}
    health = client.get(f"/api/health?workspace={ws_id}").json()
    assert health["workspace"] == ws_id
    assert health["repo"] == str(repo.resolve())
    assert health["index_version"], "上传后必须建立索引"

    finished = threading.Event()

    def fake_run(self, issue, test_cmd="", run_id=None, **kwargs):
        self.store.create_run(run_id, str(self.s.repo_root), issue, test_cmd)
        self.store.update_run(run_id, status="ok")
        finished.set()
        return run_id, {"status": "ok", "steps": 1}

    monkeypatch.setattr(api_main.AgentRunner, "run", fake_run)
    created = client.post("/api/runs", json={"issue": "现象：加法返回差",
                                             "workspace": ws_id})
    assert created.status_code == 200, created.text
    run_id = created.json()["run_id"]
    assert finished.wait(5)

    detail = client.get(f"/api/runs/{run_id}").json()
    assert detail["workspace"] == ws_id
    assert detail["repo"] == str(repo.resolve())
    assert client.get("/api/runs?workspace=default").json()["items"] == [], \
        "默认工作区不能看到上传工作区的 run"


def test_upload_rejects_path_traversal(built_index: Settings, tmp_path: Path):
    from fastapi.testclient import TestClient

    from repopilot.api.main import create_app

    settings = dataclasses.replace(built_index, api_token="", data_dir=tmp_path / "data2")
    client = TestClient(create_app(settings))
    resp = client.post("/api/workspaces", files=[
        ("files", ("../outside.py", b"x = 1\n", "text/plain")),
        ("files", ("proj/ok.py", b"y = 2\n", "text/plain")),
    ])
    assert resp.status_code == 200, resp.text
    ws_id = resp.json()["workspace"]["id"]
    repo = tmp_path / "data2" / "workspaces" / ws_id / "repo"
    assert not (repo.parent / "outside.py").exists()
    assert not (tmp_path / "outside.py").exists()

    empty = client.post("/api/workspaces", files=[
        ("files", ("../escape.py", b"x = 1\n", "text/plain")),
    ])
    assert empty.status_code == 400
