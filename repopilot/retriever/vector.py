"""向量召回：内存矩阵 + 余弦。

为什么不用 FAISS/sqlite-vec：在 5 万 chunk 这个量级，numpy 矩阵点乘就是 2ms 级，
引入一个带 C++ 编译的依赖只会增加装不上的概率。规模真上去了再换，接口不用变。

审计修复点：
1. 加载时校验所有向量的维度一致，维度不一致直接判定索引损坏并禁用本路，
   不再用第一行维度去 reshape 整个矩阵。
2. 查询向量与库内向量维度不一致时返回可读错误，由检索层降级，不拖垮整条链路。
3. 向量状态为 unavailable 时本路直接返回空，不去解析半成品数据。
"""
from __future__ import annotations

import threading

import numpy as np

from ..indexer.embed import Embedder
from ..indexer.store import Store
from ..logging import get_logger

log = get_logger("repopilot.vector")


class VectorIndex:
    def __init__(self, store: Store, embedder: Embedder) -> None:
        self.store = store
        self.embedder = embedder
        self.ids: list[str] = []
        self.mat = np.zeros((0, embedder.dim), dtype=np.float32)
        self._version = ""
        self._ready = False
        self._lock = threading.Lock()
        self._broken_reason = ""

    def load(self, force: bool = False) -> "VectorIndex":
        version = self.store.get_meta("index_version", "") or ""
        if self._ready and not force and version == self._version:
            return self
        with self._lock:                               # 双检：并发 run 只加载一次矩阵
            if self._ready and not force and version == self._version:
                return self
            ids: list[str] = []
            mat = np.zeros((0, self.embedder.dim), dtype=np.float32)
            self._broken_reason = ""
            status = self.store.get_meta("vector_status", "") or ""
            if status != "unavailable":
                raw_ids, blobs, dims = self.store.vectors_all()
                if raw_ids:
                    unique = set(dims)
                    if len(unique) != 1:
                        self._broken_reason = f"索引中存在 {len(unique)} 种向量维度 {sorted(unique)}，请重建索引"
                        log.error(self._broken_reason)
                    else:
                        dim = int(dims[0])
                        expected = dim * 4
                        bad = [cid for cid, blob in zip(raw_ids, blobs)
                               if blob is None or len(blob) != expected]
                        if bad:
                            self._broken_reason = f"{len(bad)} 条向量字节长度异常，请重建索引"
                            log.error(self._broken_reason)
                        elif dim <= 0:
                            self._broken_reason = f"向量维度非法: {dim}"
                        else:
                            mat = np.frombuffer(b"".join(blobs), dtype=np.float32).reshape(len(raw_ids), dim)
                            mat = mat / np.maximum(np.linalg.norm(mat, axis=1, keepdims=True), 1e-9)
                            ids = raw_ids
            self.mat = mat
            self.ids = ids
            self._version = version
            self._ready = True
            return self

    def search(self, query: str, k: int = 20) -> list[tuple[str, float]]:
        self.load()
        if self._broken_reason:
            raise RuntimeError(self._broken_reason)
        if not self.ids or self.mat.size == 0:
            return []
        q = self.embedder.embed([query])[0]
        if q.ndim != 1 or q.shape[0] != self.mat.shape[1]:
            raise RuntimeError(
                f"查询向量维度 {q.shape[0]} 与索引向量维度 {self.mat.shape[1]} 不一致，请重建索引")
        n = float(np.linalg.norm(q))
        if n == 0:
            return []
        sims = self.mat @ (q / n)
        k = max(1, min(int(k), len(self.ids)))
        top = np.argpartition(-sims, k - 1)[:k]
        top = top[np.argsort(-sims[top])]
        return [(self.ids[i], float(sims[i])) for i in top]
