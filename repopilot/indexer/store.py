"""SQLite 存储层：索引、记忆、运行状态、事件队列全放一个库。

审计修复点：
1. 连接改为线程内复用。旧实现每条查询开一次连接，一次 locate 能开到 50+ 次；
   嵌套 `batch()` 又各自持有独立连接，内层结束会把外层连接提前关掉。
2. `create_run` 使用 `INSERT OR IGNORE` 并返回是否插入成功，重复 run_id 不再抛裸 IntegrityError。
3. `update_run` 只接受白名单列，字段名不来自外部输入。
4. 增加 schema 版本、终态运行记录的保留与清理、查询条数上限。
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from ..constants import TERMINAL_STATUSES
from ..languages import language_for_path

SCHEMA_VERSION = 2
TERMINAL_RUN_SQL = "(" + ",".join(f"'{s}'" for s in sorted(TERMINAL_STATUSES)) + ")"

SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;

CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);

CREATE TABLE IF NOT EXISTS files (
  path TEXT PRIMARY KEY, sha1 TEXT NOT NULL, mtime REAL, size INTEGER,
  is_test INTEGER DEFAULT 0, lang TEXT DEFAULT 'python'
);

CREATE TABLE IF NOT EXISTS symbols (
  id TEXT PRIMARY KEY, file TEXT NOT NULL, name TEXT NOT NULL, qualname TEXT NOT NULL,
  kind TEXT NOT NULL, start INTEGER NOT NULL, "end" INTEGER NOT NULL,
  signature TEXT DEFAULT '', docstring TEXT DEFAULT '', parent TEXT
);
CREATE INDEX IF NOT EXISTS idx_symbols_name ON symbols(name);
CREATE INDEX IF NOT EXISTS idx_symbols_qualname ON symbols(qualname);
CREATE INDEX IF NOT EXISTS idx_symbols_file ON symbols(file);
CREATE INDEX IF NOT EXISTS idx_symbols_parent ON symbols(parent);

CREATE TABLE IF NOT EXISTS edges (
  src TEXT NOT NULL, dst TEXT NOT NULL, type TEXT NOT NULL,
  confidence REAL DEFAULT 1.0, PRIMARY KEY (src, dst, type)
);
CREATE INDEX IF NOT EXISTS idx_edges_dst ON edges(dst);

CREATE TABLE IF NOT EXISTS chunks (
  id TEXT PRIMARY KEY, symbol_id TEXT NOT NULL, file TEXT NOT NULL,
  start INTEGER, "end" INTEGER, text TEXT NOT NULL, tokens INTEGER DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_chunks_file ON chunks(file);
CREATE INDEX IF NOT EXISTS idx_chunks_symbol ON chunks(symbol_id);

CREATE TABLE IF NOT EXISTS vectors (chunk_id TEXT PRIMARY KEY, dim INTEGER, vec BLOB);

-- 原始引用记录：边是"派生数据"。文件改动时只重算它的 raw_refs，
-- 再整体重建边（纯 join，十万级也只要几百毫秒），避免符号 id 变化导致旧边悬空。
CREATE TABLE IF NOT EXISTS raw_refs (
  file TEXT NOT NULL, caller TEXT NOT NULL, callee TEXT NOT NULL,
  kind TEXT NOT NULL, PRIMARY KEY (file, caller, callee, kind)
);
CREATE INDEX IF NOT EXISTS idx_raw_refs_callee ON raw_refs(callee);

CREATE TABLE IF NOT EXISTS file_imports (
  file TEXT NOT NULL, module TEXT NOT NULL, PRIMARY KEY (file, module)
);

CREATE TABLE IF NOT EXISTS memories (
  id TEXT PRIMARY KEY, kind TEXT NOT NULL, text TEXT NOT NULL,
  created REAL, last_access REAL, strength REAL DEFAULT 1.0, tags TEXT DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_memories_kind ON memories(kind);

CREATE TABLE IF NOT EXISTS facts (
  id TEXT PRIMARY KEY, subject TEXT, content TEXT, source TEXT,
  created REAL, updated REAL
);
CREATE INDEX IF NOT EXISTS idx_facts_subject ON facts(subject);

CREATE TABLE IF NOT EXISTS runs (
  id TEXT PRIMARY KEY, repo TEXT, issue TEXT, test_cmd TEXT,
  status TEXT DEFAULT 'queued', created REAL, updated REAL,
  state TEXT DEFAULT '{}', patch TEXT DEFAULT '', trace_id TEXT DEFAULT ''
);

CREATE TABLE IF NOT EXISTS events (
  seq INTEGER PRIMARY KEY AUTOINCREMENT, run_id TEXT NOT NULL,
  ts REAL, type TEXT, payload TEXT
);
CREATE INDEX IF NOT EXISTS idx_events_run ON events(run_id, seq);
"""

_RUN_COLUMNS = frozenset({"repo", "issue", "test_cmd", "status", "state", "patch", "trace_id"})


class Store:
    def __init__(self, db_path: Path | str) -> None:
        self.db_path = str(db_path)
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._local = threading.local()
        with self._conn() as c:
            version = int(c.execute("PRAGMA user_version").fetchone()[0] or 0)
            if version > SCHEMA_VERSION:
                raise RuntimeError(
                    f"数据库 schema 版本 {version} 高于本程序支持的 {SCHEMA_VERSION}，请升级 RepoPilot")
            c.executescript(SCHEMA)
            if version < SCHEMA_VERSION:
                self._migrate(c, version)
                c.execute(f"PRAGMA user_version={SCHEMA_VERSION}")
            c.execute("INSERT OR IGNORE INTO meta(key,value) VALUES('schema_version',?)",
                      (str(SCHEMA_VERSION),))

    @staticmethod
    def _migrate(c: sqlite3.Connection, version: int) -> None:
        """schema v1 起 files.lang 固定写 python；v2 按后缀回填真实语言。"""
        if version < 2:
            rows = list(c.execute("SELECT path FROM files"))
            updates = [(lang, path) for (path,) in rows
                       if (lang := language_for_path(path)) is not None]
            if updates:
                c.executemany("UPDATE files SET lang=? WHERE path=?", updates)

    # ---------------- 连接 ----------------
    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=30, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA busy_timeout=30000")
        conn.execute("PRAGMA synchronous=NORMAL")
        return conn

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        cached = getattr(self._local, "conn", None)
        if cached is not None:            # 批量模式：复用同一连接，由 batch/commit 控制提交
            yield cached
            return
        conn = getattr(self._local, "persistent", None)
        if conn is None:
            conn = self._connect()
            self._local.persistent = conn
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise

    @contextmanager
    def batch(self) -> Iterator[None]:
        """整批写共用事务；嵌套调用只增加深度，不会关闭外层连接。"""
        depth = int(getattr(self._local, "depth", 0) or 0)
        if depth > 0:
            self._local.depth = depth + 1
            try:
                yield
            finally:
                self._local.depth = depth
            return
        conn = self._connect()
        self._local.conn = conn
        self._local.depth = 1
        try:
            yield
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            self._local.depth = 0
            self._local.conn = None
            conn.close()

    def commit(self) -> None:
        conn = getattr(self._local, "conn", None) or getattr(self._local, "persistent", None)
        if conn is not None:
            conn.commit()

    def close(self) -> None:
        conn = getattr(self._local, "persistent", None)
        if conn is not None:
            try:
                conn.close()
            finally:
                self._local.persistent = None

    # ---------------- meta ----------------
    def set_meta(self, key: str, value: str) -> None:
        with self._lock, self._conn() as c:
            c.execute("INSERT INTO meta(key,value) VALUES(?,?) "
                      "ON CONFLICT(key) DO UPDATE SET value=excluded.value", (key, value))

    def get_meta(self, key: str, default: str | None = None) -> str | None:
        with self._conn() as c:
            row = c.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return row["value"] if row else default

    def bump_version(self, version: str) -> None:
        with self._lock, self._conn() as c:
            c.execute("INSERT INTO meta(key,value) VALUES('index_version',?) "
                      "ON CONFLICT(key) DO UPDATE SET value=excluded.value", (version,))
            c.execute("INSERT INTO meta(key,value) VALUES('indexed_at',?) "
                      "ON CONFLICT(key) DO UPDATE SET value=excluded.value", (str(time.time()),))

    # ---------------- files ----------------
    def file_rows(self) -> dict[str, sqlite3.Row]:
        with self._conn() as c:
            return {r["path"]: r for r in c.execute("SELECT * FROM files")}

    def upsert_file(self, path: str, sha1: str, mtime: float, size: int,
                    is_test: bool, lang: str = "") -> None:
        lang = lang or language_for_path(path) or "unknown"
        with self._lock, self._conn() as c:
            c.execute(
                "INSERT INTO files(path,sha1,mtime,size,is_test,lang) VALUES(?,?,?,?,?,?) "
                "ON CONFLICT(path) DO UPDATE SET sha1=excluded.sha1,mtime=excluded.mtime,"
                "size=excluded.size,is_test=excluded.is_test,lang=excluded.lang",
                (path, sha1, mtime, size, int(is_test), lang),
            )

    def delete_file_cascade(self, path: str) -> None:
        with self._lock, self._conn() as c:
            c.execute("DELETE FROM edges WHERE src IN (SELECT id FROM symbols WHERE file=?) "
                      "OR dst IN (SELECT id FROM symbols WHERE file=?)", (path, path))
            c.execute("DELETE FROM vectors WHERE chunk_id IN (SELECT id FROM chunks WHERE file=?)", (path,))
            c.execute("DELETE FROM chunks WHERE file=?", (path,))
            c.execute("DELETE FROM raw_refs WHERE file=?", (path,))
            c.execute("DELETE FROM file_imports WHERE file=?", (path,))
            c.execute("DELETE FROM symbols WHERE file=?", (path,))
            c.execute("DELETE FROM files WHERE path=?", (path,))

    def clear_index(self) -> None:
        with self._lock, self._conn() as c:
            for t in ("files", "symbols", "edges", "chunks", "vectors", "raw_refs", "file_imports"):
                c.execute(f"DELETE FROM {t}")

    # ---------------- raw refs（派生边的源头） ----------------
    def add_raw_refs(self, file: str, refs: list[tuple[str, str, str]]) -> None:
        if not refs:
            return
        with self._lock, self._conn() as c:
            c.executemany(
                "INSERT OR REPLACE INTO raw_refs(file,caller,callee,kind) VALUES(?,?,?,?)",
                [(file, caller, callee, kind) for caller, callee, kind in refs],
            )

    def add_file_imports(self, file: str, modules: list[str]) -> None:
        if not modules:
            return
        with self._lock, self._conn() as c:
            c.executemany("INSERT OR REPLACE INTO file_imports(file,module) VALUES(?,?)",
                          [(file, m) for m in modules])

    def all_raw_refs(self) -> list[sqlite3.Row]:
        with self._conn() as c:
            return list(c.execute("SELECT * FROM raw_refs"))

    def all_file_imports(self) -> list[sqlite3.Row]:
        with self._conn() as c:
            return list(c.execute("SELECT * FROM file_imports"))

    def add_file_bundle(self, rel: str, sha1: str, mtime: float, size: int, is_test: bool,
                        symbols: list, refs: list[tuple[str, str, str]], modules: list[str],
                        chunks: list, vectors: list[tuple[str, int, bytes]] | None = None,
                        lang: str = "") -> None:
        """一个文件的所有写入放进同一个事务。"""
        lang = lang or language_for_path(rel) or "unknown"
        with self._lock, self._conn() as c:
            if symbols:
                c.executemany(
                    "INSERT OR REPLACE INTO symbols(id,file,name,qualname,kind,start,\"end\",signature,docstring,parent) "
                    "VALUES(?,?,?,?,?,?,?,?,?,?)",
                    [(s.id, s.file, s.name, s.qualname, s.kind, s.start, s.end, s.signature, s.docstring, s.parent)
                     for s in symbols],
                )
            if refs:
                c.executemany("INSERT OR REPLACE INTO raw_refs(file,caller,callee,kind) VALUES(?,?,?,?)",
                              [(rel, caller, callee, kind) for caller, callee, kind in refs])
            if modules:
                c.executemany("INSERT OR REPLACE INTO file_imports(file,module) VALUES(?,?)",
                              [(rel, m) for m in modules])
            if chunks:
                c.executemany(
                    "INSERT OR REPLACE INTO chunks(id,symbol_id,file,start,\"end\",text,tokens) VALUES(?,?,?,?,?,?,?)",
                    [(ch.id, ch.symbol_id, ch.file, ch.start, ch.end, ch.text, ch.tokens) for ch in chunks],
                )
            if vectors:
                c.executemany("INSERT OR REPLACE INTO vectors(chunk_id,dim,vec) VALUES(?,?,?)", vectors)
            c.execute(
                "INSERT INTO files(path,sha1,mtime,size,is_test,lang) VALUES(?,?,?,?,?,?) "
                "ON CONFLICT(path) DO UPDATE SET sha1=excluded.sha1,mtime=excluded.mtime,"
                "size=excluded.size,is_test=excluded.is_test,lang=excluded.lang",
                (rel, sha1, mtime, size, int(is_test), lang),
            )

    def replace_edges(self, edges: list) -> None:
        with self._lock, self._conn() as c:
            c.execute("DELETE FROM edges")
            c.executemany(
                "INSERT OR REPLACE INTO edges(src,dst,type,confidence) VALUES(?,?,?,?)",
                [(e.src, e.dst, e.type, e.confidence) for e in edges],
            )

    # ---------------- symbols / edges / chunks ----------------
    def add_symbols(self, syms: list) -> None:
        if not syms:
            return
        with self._lock, self._conn() as c:
            c.executemany(
                "INSERT OR REPLACE INTO symbols(id,file,name,qualname,kind,start,\"end\",signature,docstring,parent) "
                "VALUES(?,?,?,?,?,?,?,?,?,?)",
                [(s.id, s.file, s.name, s.qualname, s.kind, s.start, s.end, s.signature, s.docstring, s.parent)
                 for s in syms],
            )

    def add_edges(self, edges: list) -> None:
        if not edges:
            return
        with self._lock, self._conn() as c:
            c.executemany(
                "INSERT OR REPLACE INTO edges(src,dst,type,confidence) VALUES(?,?,?,?)",
                [(e.src, e.dst, e.type, e.confidence) for e in edges],
            )

    def add_chunks(self, chunks: list, vectors: list[tuple[str, int, bytes]] | None = None) -> None:
        if not chunks:
            return
        with self._lock, self._conn() as c:
            c.executemany(
                "INSERT OR REPLACE INTO chunks(id,symbol_id,file,start,\"end\",text,tokens) VALUES(?,?,?,?,?,?,?)",
                [(ch.id, ch.symbol_id, ch.file, ch.start, ch.end, ch.text, ch.tokens) for ch in chunks],
            )
            if vectors:
                c.executemany("INSERT OR REPLACE INTO vectors(chunk_id,dim,vec) VALUES(?,?,?)", vectors)

    def all_symbols(self) -> list[sqlite3.Row]:
        with self._conn() as c:
            return list(c.execute("SELECT * FROM symbols"))

    def symbols_by_name(self, name: str, limit: int = 20) -> list[sqlite3.Row]:
        limit = max(1, min(int(limit), 200))
        with self._conn() as c:
            return list(c.execute(
                "SELECT * FROM symbols WHERE name=? OR qualname=? LIMIT ?", (name, name, limit)))

    def symbols_like(self, fragment: str, limit: int = 20) -> list[sqlite3.Row]:
        limit = max(1, min(int(limit), 200))
        like = f"%{fragment}%"
        with self._conn() as c:
            return list(c.execute(
                "SELECT * FROM symbols WHERE qualname LIKE ? OR name LIKE ? LIMIT ?", (like, like, limit)))

    def symbol(self, sid: str) -> sqlite3.Row | None:
        with self._conn() as c:
            return c.execute("SELECT * FROM symbols WHERE id=?", (sid,)).fetchone()

    def all_edges(self) -> list[tuple[str, str, str, float]]:
        with self._conn() as c:
            return [(r["src"], r["dst"], r["type"], r["confidence"]) for r in c.execute("SELECT * FROM edges")]

    def all_chunks(self) -> list[sqlite3.Row]:
        with self._conn() as c:
            return list(c.execute("SELECT * FROM chunks ORDER BY file, start"))

    def chunk_ids_by_symbols(self, sids: list[str]) -> list[str]:
        if not sids:
            return []
        out: list[str] = []
        with self._conn() as c:
            for i in range(0, len(sids), 400):
                batch = sids[i:i + 400]
                q = ",".join("?" * len(batch))
                out.extend(r["id"] for r in c.execute(
                    f"SELECT id FROM chunks WHERE symbol_id IN ({q})", batch))
        return out

    def chunk_map_by_symbols(self, sids: list[str]) -> dict[str, list[str]]:
        """批量取 symbol 到 chunk_ids 的映射，替代每个符号一次查询。"""
        if not sids:
            return {}
        out: dict[str, list[str]] = {}
        with self._conn() as c:
            for i in range(0, len(sids), 400):
                batch = sids[i:i + 400]
                q = ",".join("?" * len(batch))
                for r in c.execute(f"SELECT id, symbol_id FROM chunks WHERE symbol_id IN ({q})", batch):
                    out.setdefault(r["symbol_id"], []).append(r["id"])
        return out

    def chunks_by_ids(self, ids: list[str]) -> dict[str, sqlite3.Row]:
        if not ids:
            return {}
        out: dict[str, sqlite3.Row] = {}
        with self._conn() as c:
            for i in range(0, len(ids), 400):
                batch = ids[i:i + 400]
                q = ",".join("?" * len(batch))
                for r in c.execute(f"SELECT * FROM chunks WHERE id IN ({q})", batch):
                    out[r["id"]] = r
        return out

    def chunks_by_file(self, file: str) -> list[sqlite3.Row]:
        with self._conn() as c:
            return list(c.execute("SELECT * FROM chunks WHERE file=? ORDER BY start", (file,)))

    def symbol_labels(self, ids: list[str]) -> dict[str, str]:
        if not ids:
            return {}
        out: dict[str, str] = {}
        with self._conn() as c:
            for i in range(0, len(ids), 400):
                batch = ids[i:i + 400]
                q = ",".join("?" * len(batch))
                for r in c.execute(f"SELECT id, qualname FROM symbols WHERE id IN ({q})", batch):
                    out[r["id"]] = r["qualname"]
        return out

    def vectors_all(self) -> tuple[list[str], list[bytes], list[int]]:
        with self._conn() as c:
            rows = list(c.execute("SELECT chunk_id, dim, vec FROM vectors ORDER BY chunk_id"))
        return ([r["chunk_id"] for r in rows], [r["vec"] for r in rows], [r["dim"] for r in rows])

    def vector_chunk_ids(self) -> set[str]:
        with self._conn() as c:
            return {r["chunk_id"] for r in c.execute("SELECT chunk_id FROM vectors")}

    def clear_vectors(self) -> None:
        with self._lock, self._conn() as c:
            c.execute("DELETE FROM vectors")

    def add_vectors(self, vectors: list[tuple[str, int, bytes]]) -> None:
        if not vectors:
            return
        with self._lock, self._conn() as c:
            c.executemany("INSERT OR REPLACE INTO vectors(chunk_id,dim,vec) VALUES(?,?,?)", vectors)

    # ---------------- runs / events ----------------
    def create_run(self, run_id: str, repo: str, issue: str, test_cmd: str) -> bool:
        """返回 True 表示新插入；False 表示 run_id 已存在。"""
        now = time.time()
        with self._lock, self._conn() as c:
            cur = c.execute(
                "INSERT OR IGNORE INTO runs(id,repo,issue,test_cmd,status,created,updated) VALUES(?,?,?,?,?,?,?)",
                (run_id, repo, issue, test_cmd, "queued", now, now))
            return cur.rowcount == 1

    def update_run(self, run_id: str, **fields: Any) -> None:
        if not fields:
            return
        bad = set(fields) - _RUN_COLUMNS
        if bad:
            raise ValueError(f"update_run 不接受字段: {', '.join(sorted(bad))}")
        fields["updated"] = time.time()
        cols = ",".join(f"{k}=?" for k in fields)
        with self._lock, self._conn() as c:
            c.execute(f"UPDATE runs SET {cols} WHERE id=?", (*fields.values(), run_id))

    def get_run(self, run_id: str) -> sqlite3.Row | None:
        with self._conn() as c:
            return c.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone()

    def list_runs(self, limit: int = 50) -> list[sqlite3.Row]:
        limit = max(1, min(int(limit), 1_000))
        with self._conn() as c:
            return list(c.execute("SELECT * FROM runs ORDER BY created DESC LIMIT ?", (limit,)))

    def add_event(self, run_id: str, type_: str, payload: dict) -> int:
        with self._lock, self._conn() as c:
            cur = c.execute("INSERT INTO events(run_id,ts,type,payload) VALUES(?,?,?,?)",
                            (run_id, time.time(), type_, json.dumps(payload, ensure_ascii=False)))
            return int(cur.lastrowid)

    def events_since(self, run_id: str, seq: int = 0, limit: int = 500) -> list[sqlite3.Row]:
        seq = max(0, int(seq))
        limit = max(1, min(int(limit), 1_000))
        with self._conn() as c:
            return list(c.execute(
                "SELECT * FROM events WHERE run_id=? AND seq>? ORDER BY seq LIMIT ?",
                (run_id, seq, limit)))

    def prune(self, retention_days: int = 30, max_runs: int = 1_000) -> int:
        """清理终态历史，进行中的 run 始终保留。返回删除的 run 数。"""
        cutoff = time.time() - max(1, retention_days) * 86_400
        removed = 0
        with self._lock, self._conn() as c:
            ids = [r["id"] for r in c.execute(
                f"SELECT id FROM runs WHERE status IN {TERMINAL_RUN_SQL} AND updated < ?", (cutoff,))]
            for rid in ids:
                c.execute("DELETE FROM events WHERE run_id=?", (rid,))
                c.execute("DELETE FROM runs WHERE id=?", (rid,))
                removed += 1
            if max_runs > 0:
                stale = [r["id"] for r in c.execute(
                    f"SELECT id FROM runs WHERE status IN {TERMINAL_RUN_SQL} "
                    "ORDER BY created DESC LIMIT -1 OFFSET ?", (max(1, max_runs),))]
                for rid in stale:
                    c.execute("DELETE FROM events WHERE run_id=?", (rid,))
                    c.execute("DELETE FROM runs WHERE id=?", (rid,))
                    removed += 1
        return removed

    # ---------------- memories / facts ----------------
    def add_memory(self, mid: str, kind: str, text: str, strength: float = 1.0, tags: str = "") -> None:
        now = time.time()
        with self._lock, self._conn() as c:
            c.execute("INSERT OR REPLACE INTO memories(id,kind,text,created,last_access,strength,tags) "
                      "VALUES(?,?,?,?,?,?,?)", (mid, kind, text, now, now, strength, tags))

    def list_memories(self, kind: str | None = None, limit: int = 200) -> list[sqlite3.Row]:
        limit = max(1, min(int(limit), 2_000))
        with self._conn() as c:
            if kind:
                return list(c.execute(
                    "SELECT * FROM memories WHERE kind=? ORDER BY last_access DESC LIMIT ?", (kind, limit)))
            return list(c.execute("SELECT * FROM memories ORDER BY last_access DESC LIMIT ?", (limit,)))

    def touch_memory(self, mid: str, strength: float) -> None:
        with self._lock, self._conn() as c:
            c.execute("UPDATE memories SET last_access=?, strength=? WHERE id=?",
                      (time.time(), strength, mid))

    def delete_memory(self, mid: str) -> None:
        with self._lock, self._conn() as c:
            c.execute("DELETE FROM memories WHERE id=?", (mid,))

    def add_fact(self, fid: str, subject: str, content: str, source: str) -> None:
        now = time.time()
        with self._lock, self._conn() as c:
            c.execute("INSERT INTO facts(id,subject,content,source,created,updated) VALUES(?,?,?,?,?,?) "
                      "ON CONFLICT(id) DO UPDATE SET content=excluded.content,updated=excluded.updated",
                      (fid, subject, content, source, now, now))

    def search_facts(self, subject: str, limit: int = 10) -> list[sqlite3.Row]:
        limit = max(1, min(int(limit), 200))
        with self._conn() as c:
            return list(c.execute("SELECT * FROM facts WHERE subject=? LIMIT ?", (subject, limit)))

    def list_facts(self, limit: int = 200) -> list[sqlite3.Row]:
        limit = max(1, min(int(limit), 2_000))
        with self._conn() as c:
            return list(c.execute("SELECT * FROM facts ORDER BY updated DESC LIMIT ?", (limit,)))

    # ---------------- stats ----------------
    def stats(self) -> dict[str, int]:
        with self._conn() as c:
            return {
                "files": c.execute("SELECT COUNT(*) n FROM files").fetchone()["n"],
                "symbols": c.execute("SELECT COUNT(*) n FROM symbols").fetchone()["n"],
                "edges": c.execute("SELECT COUNT(*) n FROM edges").fetchone()["n"],
                "chunks": c.execute("SELECT COUNT(*) n FROM chunks").fetchone()["n"],
                "vectors": c.execute("SELECT COUNT(*) n FROM vectors").fetchone()["n"],
            }
