"""全局配置。所有可调项都收敛到这里，禁止散落在模块里。

设计原则（沿用竞品调研结论 D2/D3）：配置只有一层，不引入复杂的配置框架。
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _e(key: str, default: str) -> str:
    return os.environ.get(key, default)


@dataclass(slots=True)
class Settings:
    repo_root: Path
    data_dir: Path

    # ---- LLM ----
    llm_model: str = "gpt-4o-mini"
    llm_base_url: str | None = None
    llm_api_key: str | None = None
    llm_temperature: float = 0.0

    # ---- 向量 ----
    embed_provider: str = "hash"          # hash（离线确定性） | openai
    embed_model: str = "text-embedding-3-small"
    embed_dim: int = 256

    # ---- 上下文治理 ----
    map_token_budget: int = 1200          # Aider 式签名地图预算
    pack_token_budget: int = 6000         # 检索上下文预算
    max_patch_bytes: int = 20_000         # 超大补丁视为失控信号

    # ---- 预算三闸 ----
    max_steps: int = 12
    max_tokens: int = 200_000
    wall_clock_s: int = 900

    # ---- 沙箱 ----
    sandbox: str = "auto"                 # auto | docker | subprocess
    sandbox_image: str = "python:3.11-slim"
    sandbox_cpus: float = 1.0
    sandbox_memory: str = "1g"
    sandbox_timeout_s: int = 180
    sandbox_network: str = "none"         # none | host
    sandbox_read_only_root: bool = True

    # ---- 索引服务 ----
    index_watch_interval: float = 5.0
    index_full_rebuild_interval: float = 3600.0
    index_exclude_dirs: tuple[str, ...] = (
        ".git", ".venv", "venv", "node_modules", "__pycache__", ".mypy_cache",
        ".pytest_cache", "dist", "build", ".tox", "site-packages",
    )

    # ---- 记忆 ----
    memorybank_half_life_h: float = 72.0
    memory_max_items: int = 500

    # ---- 人工介入 / 观测 ----
    require_approval: bool = False
    otel_endpoint: str | None = None

    extra: dict[str, str] = field(default_factory=dict)

    @property
    def db_path(self) -> Path:
        return self.data_dir / "repopilot.db"

    @property
    def trace_dir(self) -> Path:
        return self.data_dir / "traces"

    @property
    def has_llm(self) -> bool:
        return bool(self.llm_api_key) or bool(os.environ.get("OPENAI_API_KEY"))

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.trace_dir.mkdir(parents=True, exist_ok=True)

    def validate(self) -> "Settings":
        """对来自环境变量的数值做范围校验，杜绝误配（如 embed_dim=999999 导致 OOM）。"""
        self.embed_dim = max(32, min(self.embed_dim, 4096))
        self.max_steps = max(1, min(self.max_steps, 100))
        self.max_tokens = max(1_000, min(self.max_tokens, 10_000_000))
        self.wall_clock_s = max(10, min(self.wall_clock_s, 86_400))
        self.sandbox_timeout_s = max(5, min(self.sandbox_timeout_s, 3600))
        self.index_watch_interval = max(0.1, self.index_watch_interval)
        self.index_full_rebuild_interval = max(self.index_watch_interval,
                                               self.index_full_rebuild_interval)
        if self.sandbox not in ("auto", "docker", "subprocess"):
            raise ValueError(f"REPOPILOT_SANDBOX 取值非法: {self.sandbox}（应为 auto|docker|subprocess）")
        if self.embed_provider not in ("hash", "openai"):
            raise ValueError(f"REPOPILOT_EMBED_PROVIDER 取值非法: {self.embed_provider}（应为 hash|openai）")
        return self

    @classmethod
    def load(
        cls,
        repo_root: str | os.PathLike[str] | None = None,
        data_dir: str | os.PathLike[str] | None = None,
    ) -> "Settings":
        root = Path(repo_root or _e("REPOPILOT_REPO", ".")).resolve()
        dd = Path(data_dir or _e("REPOPILOT_DATA", str(root / ".repopilot"))).resolve()
        s = cls(
            repo_root=root,
            data_dir=dd,
            llm_model=_e("REPOPILOT_LLM_MODEL", "gpt-4o-mini"),
            llm_base_url=os.environ.get("REPOPILOT_LLM_BASE_URL") or None,
            llm_api_key=os.environ.get("REPOPILOT_LLM_API_KEY") or os.environ.get("OPENAI_API_KEY") or None,
            embed_provider=_e("REPOPILOT_EMBED_PROVIDER", "hash"),
            embed_model=_e("REPOPILOT_EMBED_MODEL", "text-embedding-3-small"),
            embed_dim=int(_e("REPOPILOT_EMBED_DIM", "256")),
            map_token_budget=int(_e("REPOPILOT_MAP_TOKENS", "1200")),
            pack_token_budget=int(_e("REPOPILOT_PACK_TOKENS", "6000")),
            max_steps=int(_e("REPOPILOT_MAX_STEPS", "12")),
            max_tokens=int(_e("REPOPILOT_MAX_TOKENS", "200000")),
            wall_clock_s=int(_e("REPOPILOT_WALL_CLOCK", "900")),
            sandbox=_e("REPOPILOT_SANDBOX", "auto"),
            sandbox_image=_e("REPOPILOT_SANDBOX_IMAGE", "python:3.11-slim"),
            sandbox_timeout_s=int(_e("REPOPILOT_SANDBOX_TIMEOUT", "180")),
            sandbox_network=_e("REPOPILOT_SANDBOX_NETWORK", "none"),
            index_watch_interval=float(_e("REPOPILOT_WATCH_INTERVAL", "5")),
            index_full_rebuild_interval=float(_e("REPOPILOT_FULL_REBUILD", "3600")),
            memorybank_half_life_h=float(_e("REPOPILOT_MEM_HALF_LIFE", "72")),
            require_approval=_e("REPOPILOT_REQUIRE_APPROVAL", "0") in ("1", "true", "True"),
            otel_endpoint=os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT") or None,
        )
        s.validate()
        s.ensure_dirs()
        return s
