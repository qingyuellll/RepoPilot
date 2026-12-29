"""全局配置。所有可调项都收敛到这里，禁止散落在模块里。

安全边界（审计修复的核心）：
1. 仓库目录是**不可信输入**。仓库里的 `.env` 可能来自任何提交者，因此默认完全不读；
   只有显式 `REPOPILOT_TRUST_REPO_ENV=1` 或 `Settings.load(trust_repo_env=True)` 才加载。
2. 可信配置只来自两处：进程环境变量，以及用户主目录下的
   `~/.config/repopilot/.env`（Windows 为 `%APPDATA%/repopilot/.env`），
   或显式指定的 `REPOPILOT_ENV_FILE`。
3. 所有数值配置都带键名做范围校验。配置错误在启动阶段失败，并指出具体键。
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path

from .logging import get_logger

log = get_logger("repopilot.config")

_TRUTHY = {"1", "true", "yes", "on"}
_FALSY = {"0", "false", "no", "off"}
_DEFAULT_EXCLUDES = (
    ".git", ".repopilot", ".venv", "venv", "node_modules", "__pycache__",
    ".mypy_cache", ".pytest_cache", ".ruff_cache", "dist", "build", ".tox",
    "site-packages", ".idea", ".vscode",
)
_MEMORY_RE = re.compile(r"^[1-9][0-9]*(?:[kmg])?$", re.I)
# 目标仓库 .env 即使被信任，也跳过密钥与地址类键：它们能把模型请求重定向或读取宿主密钥。
_SECRET_KEY_RE = re.compile(
    r"(API_?KEY|ACCESS_?KEY|SECRET|TOKEN|PASSWORD|PASSWD|CREDENTIAL|"
    r"PRIVATE_?KEY|BASE_?URL|PROXY|NEO4J_)",
    re.I,
)


_APP_ROOT = Path(__file__).resolve().parents[1]


def _app_env_file() -> Path | None:
    """源码运行时的应用根目录 .env；安装到 site-packages 后不存在该目录。"""
    if (_APP_ROOT / "pyproject.toml").is_file() and (_APP_ROOT / ".env").is_file():
        return _APP_ROOT / ".env"
    return None


def _env_file_candidates() -> list[Path]:
    out: list[Path] = []
    explicit = os.environ.get("REPOPILOT_ENV_FILE")
    if explicit:
        out.append(Path(explicit).expanduser())
    else:
        app_env = _app_env_file()
        if app_env is not None:
            out.append(app_env)
        out.append(Path.home() / ".config" / "repopilot" / ".env")
        appdata = os.environ.get("APPDATA")
        if appdata:
            out.append(Path(appdata) / "repopilot" / ".env")
    return out


def _read_env_file(path: Path) -> dict[str, str]:
    """解析 KEY=VALUE。只解析，不写 os.environ，调用方决定信任级别。"""
    if not path.exists() or not path.is_file():
        return {}
    values: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip().strip('"').strip("'")
        if key:
            values[key] = value
    return values


def _apply_trusted_env(values: dict[str, str], *, allow_sensitive: bool = True) -> None:
    """把可信文件里的键注入进程环境；真实环境变量优先级更高。

    `allow_sensitive=False` 用于目标仓库的 .env：密钥、token 与 base URL 一律跳过，
    仓库提交者无法借此读取宿主密钥或改写模型请求地址。
    """
    skipped = 0
    for key, value in values.items():
        if not allow_sensitive and _SECRET_KEY_RE.search(key):
            skipped += 1
            continue
        os.environ.setdefault(key, value)
    if skipped:
        log.warning("目标仓库 .env 中 %s 个密钥/地址类变量已跳过", skipped)


def _load_trusted_env(trust_repo_env: bool, repo_root: Path) -> tuple[list[str], bool]:
    """加载可信用户级配置，再按最终 trust 开关决定是否读取目标仓库 .env。

    用户级配置属于可信来源，其中的 REPOPILOT_TRUST_REPO_ENV 与进程环境变量同样有效。
    """
    loaded: list[str] = []
    for path in _env_file_candidates():
        values = _read_env_file(path)
        if values:
            _apply_trusted_env(values)
            loaded.append(str(path))
    trust = trust_repo_env or _bool("REPOPILOT_TRUST_REPO_ENV", False)
    repo_env = repo_root / ".env"
    if repo_env.is_file():
        if trust:
            _apply_trusted_env(_read_env_file(repo_env), allow_sensitive=False)
            loaded.append(str(repo_env))
        else:
            log.warning(
                "忽略仓库内 .env（%s）：仓库内容不可信。"
                "确认该仓库可信后，设置 REPOPILOT_TRUST_REPO_ENV=1 或使用 --trust-repo-env。",
                repo_env,
            )
    return loaded, trust


def _str(key: str, default: str) -> str:
    return os.environ.get(key, default)


def _opt(key: str) -> str | None:
    value = os.environ.get(key)
    return value if value not in (None, "") else None


def _int(key: str, default: int, lo: int, hi: int) -> int:
    raw = os.environ.get(key)
    if raw in (None, ""):
        return default
    try:
        value = int(raw)
    except ValueError as exc:
        raise ValueError(f"{key} 必须是整数，当前值: {raw!r}") from exc
    if not lo <= value <= hi:
        raise ValueError(f"{key} 超出范围 [{lo}, {hi}]，当前值: {value}")
    return value


def _float(key: str, default: float, lo: float, hi: float) -> float:
    raw = os.environ.get(key)
    if raw in (None, ""):
        return default
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(f"{key} 必须是数字，当前值: {raw!r}") from exc
    if not lo <= value <= hi:
        raise ValueError(f"{key} 超出范围 [{lo}, {hi}]，当前值: {value}")
    return value


def _bool(key: str, default: bool = False) -> bool:
    raw = os.environ.get(key)
    if raw in (None, ""):
        return default
    value = raw.strip().lower()
    if value in _TRUTHY:
        return True
    if value in _FALSY:
        return False
    raise ValueError(f"{key} 必须是布尔值（1/0/true/false），当前值: {raw!r}")


def _origins(key: str, default: tuple[str, ...]) -> tuple[str, ...]:
    raw = os.environ.get(key)
    if raw in (None, ""):
        return default
    items = tuple(x.strip().rstrip("/") for x in raw.split(",") if x.strip())
    if not items:
        return default
    for item in items:
        if not re.match(r"^https?://[^\s/]+$", item):
            raise ValueError(f"{key} 含有非法 origin: {item!r}")
    return items


def _git_toplevel(root: Path) -> Path | None:
    """仓库的 git 顶层目录；非 git 仓库返回 None。"""
    import subprocess

    try:
        proc = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "--show-toplevel"],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=15,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    try:
        top = Path(proc.stdout.strip()).resolve()
    except OSError:
        return None
    return top if top.is_dir() else None


@dataclass(slots=True)
class Settings:
    repo_root: Path
    data_dir: Path

    # ---- 仓库根与 worktree 基准 ----
    git_root: Path | None = None      # git 顶层目录；worktree 在它上面创建
    repo_subdir: str = "."            # repo_root 相对 git_root 的路径

    # ---- LLM ----
    llm_model: str = "gpt-4o-mini"
    llm_base_url: str | None = None
    llm_api_key: str | None = None
    llm_temperature: float = 0.0
    llm_timeout_s: float = 90.0
    llm_max_retries: int = 2
    llm_max_tokens: int = 4096

    # ---- 向量 ----
    embed_provider: str = "hash"          # hash（离线确定性） | openai
    embed_model: str = "text-embedding-3-small"
    embed_dim: int = 256

    # ---- 上下文治理 ----
    map_token_budget: int = 1200
    pack_token_budget: int = 6000
    max_patch_bytes: int = 20_000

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
    sandbox_user: str | None = None       # 覆盖 Docker --user（默认 POSIX 当前 uid:gid）
    allow_unsafe_subprocess: bool = False # subprocess 沙箱的第二道显式开关
    repo_python: str | None = None        # 目标仓库使用的 Python 解释器路径
    test_command: str | None = None       # 显式测试命令模板；支持 {target} 占位符

    # ---- 索引服务 ----
    index_watch_interval: float = 5.0
    index_full_rebuild_interval: float = 3600.0
    index_exclude_dirs: tuple[str, ...] = _DEFAULT_EXCLUDES

    # ---- 记忆 ----
    memorybank_half_life_h: float = 72.0
    memory_max_items: int = 500

    # ---- 人工介入 / 观测 ----
    require_approval: bool = False
    team_mode: bool = False
    otel_endpoint: str | None = None

    # ---- 图后端 ----
    graph_backend: str = "sqlite"         # sqlite | neo4j
    neo4j_uri: str | None = None
    neo4j_user: str | None = None
    neo4j_password: str | None = None

    # ---- HTTP API ----
    api_token: str | None = None
    cors_origins: tuple[str, ...] = ("http://localhost:3000", "http://127.0.0.1:3000")
    max_concurrent_runs: int = 2
    max_run_limit: int = 200
    retention_days: int = 30

    # ---- 审计信息 ----
    trusted_env_files: tuple[str, ...] = ()
    trust_repo_env: bool = False

    @property
    def db_path(self) -> Path:
        return self.data_dir / "repopilot.db"

    @property
    def trace_dir(self) -> Path:
        return self.data_dir / "traces"

    @property
    def tmp_dir(self) -> Path:
        return self.data_dir / "tmp"

    @property
    def has_llm(self) -> bool:
        return bool(self.llm_api_key)

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.trace_dir.mkdir(parents=True, exist_ok=True)
        self.tmp_dir.mkdir(parents=True, exist_ok=True)
        if os.name != "nt":
            try:
                self.data_dir.chmod(0o700)
            except OSError:
                pass

    def validate(self) -> "Settings":
        """范围校验。任何一项非法都立即失败，并指出具体配置键。"""
        self.embed_dim = max(32, min(self.embed_dim, 4096))
        self.max_steps = max(1, min(self.max_steps, 100))
        self.max_tokens = max(1_000, min(self.max_tokens, 10_000_000))
        self.wall_clock_s = max(10, min(self.wall_clock_s, 86_400))
        self.sandbox_timeout_s = max(5, min(self.sandbox_timeout_s, 3600))
        self.index_watch_interval = max(0.1, self.index_watch_interval)
        self.index_full_rebuild_interval = max(self.index_watch_interval,
                                               self.index_full_rebuild_interval)
        self.llm_timeout_s = max(5.0, min(self.llm_timeout_s, 600.0))
        self.llm_max_retries = max(0, min(self.llm_max_retries, 5))
        self.llm_max_tokens = max(256, min(self.llm_max_tokens, 32_000))
        self.llm_temperature = max(0.0, min(self.llm_temperature, 2.0))
        self.map_token_budget = max(0, min(self.map_token_budget, 20_000))
        self.pack_token_budget = max(256, min(self.pack_token_budget, 100_000))
        self.max_patch_bytes = max(1_000, min(self.max_patch_bytes, 2_000_000))
        self.memorybank_half_life_h = max(0.1, self.memorybank_half_life_h)
        self.memory_max_items = max(10, min(self.memory_max_items, 10_000))
        self.max_concurrent_runs = max(1, min(self.max_concurrent_runs, 8))
        self.max_run_limit = max(1, min(self.max_run_limit, 1_000))
        self.retention_days = max(1, min(self.retention_days, 3_650))
        self.sandbox_cpus = max(0.1, min(self.sandbox_cpus, 16.0))
        if not _MEMORY_RE.match(self.sandbox_memory):
            raise ValueError(f"REPOPILOT_SANDBOX_MEMORY 格式非法: {self.sandbox_memory!r}（示例 1g）")
        if self.sandbox not in ("auto", "docker", "subprocess"):
            raise ValueError(f"REPOPILOT_SANDBOX 取值非法: {self.sandbox}（应为 auto|docker|subprocess）")
        if self.sandbox_network not in ("none", "host"):
            raise ValueError(f"REPOPILOT_SANDBOX_NETWORK 取值非法: {self.sandbox_network}（应为 none|host）")
        if self.embed_provider not in ("hash", "openai"):
            raise ValueError(f"REPOPILOT_EMBED_PROVIDER 取值非法: {self.embed_provider}（应为 hash|openai）")
        if self.graph_backend not in ("sqlite", "neo4j"):
            raise ValueError(f"REPOPILOT_GRAPH_BACKEND 取值非法: {self.graph_backend}（应为 sqlite|neo4j）")
        if self.graph_backend == "neo4j":
            missing = [key for key, value in (
                ("NEO4J_URI", self.neo4j_uri),
                ("NEO4J_USER", self.neo4j_user),
                ("NEO4J_PASSWORD", self.neo4j_password),
            ) if not value]
            if missing:
                raise ValueError(
                    f"REPOPILOT_GRAPH_BACKEND=neo4j 需要同时配置: {', '.join(missing)}")
        if self.api_token is not None and len(self.api_token) < 16:
            raise ValueError("REPOPILOT_API_TOKEN 至少 16 个字符；留空由服务启动时生成")
        if self.repo_python is not None and not Path(self.repo_python).is_file():
            raise ValueError(f"REPOPILOT_REPO_PYTHON 指向的解释器不存在: {self.repo_python}")
        if not self.repo_root.exists() or not self.repo_root.is_dir():
            raise ValueError(f"仓库目录不存在或不是目录: {self.repo_root}")
        if self.git_root is not None:
            if not self.git_root.is_absolute() or not self.git_root.is_dir():
                raise ValueError(f"git 顶层目录无效: {self.git_root}")
            if not self.repo_root.is_relative_to(self.git_root):
                raise ValueError(
                    f"仓库目录 {self.repo_root} 不在 git 顶层 {self.git_root} 之下")
            expected = "." if self.repo_root == self.git_root else \
                self.repo_root.relative_to(self.git_root).as_posix()
            if self.repo_subdir != expected:
                raise ValueError(
                    f"repo_subdir={self.repo_subdir!r} 与仓库目录不一致，应为 {expected!r}")
        return self

    @classmethod
    def load(
        cls,
        repo_root: str | os.PathLike[str] | None = None,
        data_dir: str | os.PathLike[str] | None = None,
        *,
        trust_repo_env: bool = False,
    ) -> "Settings":
        root = Path(repo_root or _str("REPOPILOT_REPO", ".")).expanduser().resolve()
        loaded, trust = _load_trusted_env(trust_repo_env, root)
        dd = Path(data_dir or _str("REPOPILOT_DATA", str(root / ".repopilot"))).expanduser().resolve()
        git_root = _git_toplevel(root)
        repo_subdir = "."
        if git_root is not None:
            try:
                repo_subdir = root.relative_to(git_root).as_posix()
            except ValueError:
                git_root, repo_subdir = None, "."

        s = cls(
            repo_root=root,
            data_dir=dd,
            git_root=git_root,
            repo_subdir=repo_subdir,
            llm_model=_str("REPOPILOT_LLM_MODEL", "gpt-4o-mini"),
            llm_base_url=_opt("REPOPILOT_LLM_BASE_URL"),
            llm_api_key=_opt("REPOPILOT_LLM_API_KEY") or _opt("OPENAI_API_KEY"),
            llm_temperature=_float("REPOPILOT_LLM_TEMPERATURE", 0.0, 0.0, 2.0),
            llm_timeout_s=_float("REPOPILOT_LLM_TIMEOUT", 90.0, 5.0, 600.0),
            llm_max_retries=_int("REPOPILOT_LLM_RETRIES", 2, 0, 5),
            llm_max_tokens=_int("REPOPILOT_LLM_MAX_TOKENS", 4096, 256, 32_000),
            embed_provider=_str("REPOPILOT_EMBED_PROVIDER", "hash"),
            embed_model=_str("REPOPILOT_EMBED_MODEL", "text-embedding-3-small"),
            embed_dim=_int("REPOPILOT_EMBED_DIM", 256, 32, 4096),
            map_token_budget=_int("REPOPILOT_MAP_TOKENS", 1200, 0, 20_000),
            pack_token_budget=_int("REPOPILOT_PACK_TOKENS", 6000, 256, 100_000),
            max_patch_bytes=_int("REPOPILOT_MAX_PATCH_BYTES", 20_000, 1_000, 2_000_000),
            max_steps=_int("REPOPILOT_MAX_STEPS", 12, 1, 100),
            max_tokens=_int("REPOPILOT_MAX_TOKENS", 200_000, 1_000, 10_000_000),
            wall_clock_s=_int("REPOPILOT_WALL_CLOCK", 900, 10, 86_400),
            sandbox=_str("REPOPILOT_SANDBOX", "auto"),
            sandbox_image=_str("REPOPILOT_SANDBOX_IMAGE", "python:3.11-slim"),
            sandbox_cpus=_float("REPOPILOT_SANDBOX_CPUS", 1.0, 0.1, 16.0),
            sandbox_memory=_str("REPOPILOT_SANDBOX_MEMORY", "1g"),
            sandbox_timeout_s=_int("REPOPILOT_SANDBOX_TIMEOUT", 180, 5, 3600),
            sandbox_network=_str("REPOPILOT_SANDBOX_NETWORK", "none"),
            sandbox_user=_opt("REPOPILOT_SANDBOX_USER"),
            allow_unsafe_subprocess=_bool("REPOPILOT_ALLOW_UNSAFE_SUBPROCESS", False),
            repo_python=_opt("REPOPILOT_REPO_PYTHON"),
            test_command=_opt("REPOPILOT_TEST_CMD"),
            index_watch_interval=_float("REPOPILOT_WATCH_INTERVAL", 5.0, 0.1, 86_400),
            index_full_rebuild_interval=_float("REPOPILOT_FULL_REBUILD", 3600.0, 0.1, 2_592_000),
            memorybank_half_life_h=_float("REPOPILOT_MEM_HALF_LIFE", 72.0, 0.1, 87_600),
            memory_max_items=_int("REPOPILOT_MEM_MAX_ITEMS", 500, 10, 10_000),
            require_approval=_bool("REPOPILOT_REQUIRE_APPROVAL", False),
            team_mode=_bool("REPOPILOT_TEAM", False),
            otel_endpoint=_opt("OTEL_EXPORTER_OTLP_ENDPOINT"),
            graph_backend=_str("REPOPILOT_GRAPH_BACKEND", "sqlite").lower(),
            neo4j_uri=_opt("NEO4J_URI"),
            neo4j_user=_opt("NEO4J_USER"),
            neo4j_password=_opt("NEO4J_PASSWORD"),
            api_token=_opt("REPOPILOT_API_TOKEN"),
            cors_origins=_origins("REPOPILOT_CORS_ORIGINS",
                                  ("http://localhost:3000", "http://127.0.0.1:3000")),
            max_concurrent_runs=_int("REPOPILOT_MAX_CONCURRENT_RUNS", 2, 1, 8),
            max_run_limit=_int("REPOPILOT_MAX_RUN_LIMIT", 200, 1, 1_000),
            retention_days=_int("REPOPILOT_RETENTION_DAYS", 30, 1, 3_650),
            trusted_env_files=tuple(loaded),
            trust_repo_env=trust,
        )
        s.validate()
        s.ensure_dirs()
        return s
