"""代码图查询：多跳扩展 + 路径解释。

定位：**图是第四路召回**，不是替代向量（决策 D1）。
实现：SQLite 存边，进程内建邻接表做 BFS。十万级边内存占用 < 50MB，比上 Neo4j 划算。
Neo4j 作为可选适配：需要时用 `Neo4jGraph`，接口一致。
"""
from __future__ import annotations

import os
from collections import defaultdict, deque
from typing import Iterable

from ..constants import FILE_PREFIX
from .store import Store


class CodeGraph:
    def __init__(self, store: Store, max_edges: int = 400_000) -> None:
        self.store = store
        self.max_edges = max_edges
        self._out: dict[str, list[tuple[str, str, float]]] = defaultdict(list)
        self._in: dict[str, list[tuple[str, str, float]]] = defaultdict(list)
        self._labels: dict[str, str] = {}
        self._version = ""
        self._loaded = False

    # ---------------- 加载 ----------------
    def load(self, force: bool = False) -> "CodeGraph":
        version = self.store.get_meta("index_version", "") or ""
        if self._loaded and not force and version == self._version:
            return self
        self._out.clear()
        self._in.clear()
        self._labels.clear()
        edges = self.store.all_edges()
        for src, dst, etype, conf in edges[: self.max_edges]:
            if src.startswith(FILE_PREFIX):
                self._labels.setdefault(src, src[len(FILE_PREFIX):])
            if dst.startswith(FILE_PREFIX):
                self._labels.setdefault(dst, dst[len(FILE_PREFIX):])
            self._out[src].append((dst, etype, conf))
            self._in[dst].append((src, etype, conf))
        for s in self.store.all_symbols():
            self._labels[s["id"]] = s["qualname"]
        self._version = version
        self._loaded = True
        return self

    def label(self, node: str) -> str:
        return self._labels.get(node, node[:12])

    def node_detail(self, node: str) -> dict:
        if node.startswith(FILE_PREFIX):
            return {"id": node, "kind": "file", "label": node[len(FILE_PREFIX):]}
        row = self.store.symbol(node)
        if not row:
            return {"id": node, "kind": "unknown", "label": node}
        return {"id": node, "kind": row["kind"], "label": row["qualname"],
                "file": row["file"], "start": row["start"], "end": row["end"]}

    # ---------------- 查询 ----------------
    def neighbors(self, node: str, direction: str = "both",
                  types: Iterable[str] | None = None) -> list[tuple[str, str, float, str]]:
        """返回 (neighbor, edge_type, confidence, dir)。"""
        self.load()
        want = set(types) if types else None
        out: list[tuple[str, str, float, str]] = []
        if direction in ("out", "both"):
            out += [(n, t, c, "out") for n, t, c in self._out.get(node, []) if not want or t in want]
        if direction in ("in", "both"):
            out += [(n, t, c, "in") for n, t, c in self._in.get(node, []) if not want or t in want]
        return out

    def expand(self, seeds: list[str], depth: int = 2, max_nodes: int = 200,
               types: Iterable[str] | None = None, decay: float = 0.6) -> dict[str, float]:
        """从种子出发的多跳扩展，返回 {node: 权重}，权重按跳数衰减。

        只往回走"调用/导入/继承"，不往"包含"走——包含关系会让一个类把全部方法拖进来。
        """
        self.load()
        allowed = set(types) if types else {"calls", "imports", "inherits"}
        score: dict[str, float] = {}
        q: deque[tuple[str, int, float]] = deque()
        for s in seeds:
            score[s] = 1.0
            q.append((s, 0, 1.0))
        while q and len(score) < max_nodes:
            node, hop, w = q.popleft()
            if hop >= depth:
                continue
            for nb, etype, conf, _ in self.neighbors(node, "both", allowed):
                nw = w * decay * conf
                if nb not in score or score[nb] < nw:
                    score[nb] = nw
                    q.append((nb, hop + 1, nw))
                if len(score) >= max_nodes:
                    break
        return dict(sorted(score.items(), key=lambda kv: -kv[1]))

    def shortest_path(self, src: str, dst: str, max_depth: int = 6) -> list[str] | None:
        self.load()
        if src == dst:
            return [src]
        prev: dict[str, str] = {}
        q: deque[tuple[str, int]] = deque([(src, 0)])
        seen = {src}
        while q:
            node, d = q.popleft()
            if d >= max_depth:
                continue
            for nb, _, _, _ in self.neighbors(node, "out", {"calls", "imports", "inherits"}):
                if nb in seen:
                    continue
                seen.add(nb)
                prev[nb] = node
                if nb == dst:
                    path = [dst]
                    cur = dst
                    while cur in prev:
                        cur = prev[cur]
                        path.append(cur)
                    return list(reversed(path))
                q.append((nb, d + 1))
        return None

    def explain_path(self, path: list[str]) -> str:
        """把一条节点序列翻译成人类可读的链路说明。"""
        if not path:
            return ""
        parts = [self.label(path[0])]
        for a, b in zip(path, path[1:]):
            etype = next((t for n, t, _, _ in self.neighbors(a, "out", {"calls", "imports", "inherits"}) if n == b), "rel")
            parts.append(f" --{etype}--> {self.label(b)}")
        return "".join(parts)

    def callers(self, symbol_id: str, depth: int = 1) -> list[str]:
        self.load()
        hits: list[str] = []
        frontier = {symbol_id}
        for _ in range(depth):
            nxt: set[str] = set()
            for n in frontier:
                for nb, t, _, d in self.neighbors(n, "in", {"calls"}):
                    if d == "in" and nb not in hits:
                        hits.append(nb)
                        nxt.add(nb)
            frontier = nxt
        return hits

    def ego_summary(self, symbol_id: str) -> str:
        """给 LLM 看的一跳影响面摘要（ACI 化：只给关系，不给全文）。"""
        self.load()
        out = self.neighbors(symbol_id, "out", {"calls", "inherits"})
        inn = self.neighbors(symbol_id, "in", {"calls"})
        lines = [f"{self.label(symbol_id)}"]
        if out:
            lines.append("  调用/继承: " + ", ".join(self.label(n) for n, _, _, _ in out[:12]))
        if inn:
            lines.append("  被调用: " + ", ".join(self.label(n) for n, _, _, _ in inn[:12]))
        return "\n".join(lines)

    def stats(self) -> dict[str, int]:
        self.load()
        return {"nodes": len(self._labels), "out_edges": sum(len(v) for v in self._out.values())}


class Neo4jGraph:
    """可选适配：把边灌进 Neo4j，用 Cypher 做多跳与路径查询。

    只在 REPOPILOT_GRAPH_BACKEND=neo4j 时启用；未安装 driver 时构造即抛错并由 factory 兜底。
    """

    def __init__(self, uri: str, user: str, password: str) -> None:
        from neo4j import GraphDatabase  # noqa: F401

        self.driver = GraphDatabase.driver(uri, auth=(user, password))
        self.store = None

    @classmethod
    def available(cls) -> bool:
        if os.environ.get("REPOPILOT_GRAPH_BACKEND") != "neo4j":
            return False
        try:
            import neo4j  # noqa: F401
            return True
        except Exception:  # noqa: BLE001
            return False

    def sync_from(self, store: Store) -> None:
        self.store = store
        with self.driver.session() as s:
            s.run("MATCH (n) DETACH DELETE n")
            for sym in store.all_symbols():
                s.run("MERGE (n:Symbol {id:$id}) SET n.name=$name, n.file=$file, n.kind=$kind",
                      id=sym["id"], name=sym["qualname"], file=sym["file"], kind=sym["kind"])
            for src, dst, etype, conf in store.all_edges():
                s.run(
                    "MATCH (a {id:$src}) MATCH (b {id:$dst}) MERGE (a)-[r:REL {type:$t}]->(b) SET r.conf=$c",
                    src=src, dst=dst, t=etype, c=conf,
                )

    def paths(self, src: str, dst: str, max_depth: int = 4) -> list[list[str]]:
        cypher = (
            f"MATCH p=(a {{id:$src}})-[:REL*1..{max_depth}]->(b {{id:$dst}}) "
            "RETURN [n IN nodes(p) | n.id] AS ids LIMIT 5"
        )
        with self.driver.session() as s:
            return [r["ids"] for r in s.run(cypher, src=src, dst=dst)]

    def close(self) -> None:
        self.driver.close()


def get_graph(store: Store):
    if Neo4jGraph.available():
        try:
            g = Neo4jGraph(
                os.environ.get("NEO4J_URI", "bolt://localhost:7687"),
                os.environ.get("NEO4J_USER", "neo4j"),
                os.environ.get("NEO4J_PASSWORD", "neo4j"),
            )
            g.sync_from(store)
            return _Neo4jCompat(g, store)
        except Exception:  # noqa: BLE001
            pass
    return CodeGraph(store)


class _Neo4jCompat(CodeGraph):
    """把 Neo4j 包装成与 CodeGraph 相同的接口，主链路无需感知后端。"""

    def __init__(self, neo: Neo4jGraph, store: Store) -> None:
        super().__init__(store)
        self._neo = neo

    def shortest_path(self, src: str, dst: str, max_depth: int = 6) -> list[str] | None:
        try:
            res = self._neo.paths(src, dst, min(max_depth, 4))
            return res[0] if res else None
        except Exception:  # noqa: BLE001
            return super().shortest_path(src, dst, max_depth)
