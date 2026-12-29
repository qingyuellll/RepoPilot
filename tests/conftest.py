"""测试夹具：在临时目录里造一个演示仓库 + 独立 data 目录，避免污染真实仓库。"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# 测试默认隔离真实 .env：显式指向不存在的文件，需要时由用例自行覆盖。
os.environ.setdefault("REPOPILOT_ENV_FILE", str(Path(__file__).resolve().parent / "missing.env"))

from repopilot.config import Settings  # noqa: E402
from scripts.make_demo_repo import main as make_demo  # noqa: E402


@pytest.fixture(scope="session")
def demo_settings(tmp_path_factory) -> Settings:
    base = tmp_path_factory.mktemp("repopilot-demo")
    repo = base / "repo"
    make_demo(["--out", str(repo)])
    s = Settings.load(repo, base / "data")
    s.sandbox = "subprocess"        # 单测不依赖 Docker daemon
    s.allow_unsafe_subprocess = True
    s.index_watch_interval = 0.2
    return s


@pytest.fixture(scope="session")
def built_index(demo_settings: Settings) -> Settings:
    from repopilot.indexer.builder import IndexBuilder

    rep = IndexBuilder(demo_settings).full_rebuild()
    assert rep.symbols > 0, rep.warnings
    return demo_settings


@pytest.fixture()
def store(built_index: Settings):
    from repopilot.indexer.store import Store

    return Store(built_index.db_path)
