"""向量召回：内存矩阵 + 余弦。

为什么不用 FAISS/sqlite-vec：在 5 万 chunk 这个量级，numpy 矩阵点乘就是 2ms 级，
引入一个带 C++ 编译的依赖只会增加装不上的概率。规模真上去了再换，接口不用变。
"""
from __future__ import annotations

import threading

import numpy as np

from ..indexer.embed import Embedder
from ..indexer.store import Store


class VectorIndex:
    def __init__(self, store: Store, embedder: Embedder) -> None:
        self.store = store
        self.embedder = embedder
        self.ids: list[str] = []
        self.mat = np.zeros((0, embedder.dim), dtype=np.float32)
        self._version = ""
        self._ready = False
        self._lock = threading.Lock()

    def load(self, force: bool = False) -> "VectorIndex":
        version = self.store.get_meta("index_version", "") or ""
        if self._ready and not force and version == self._version:
            return self
        with self._lock:                               # 双检：并发 run 只加载一次矩阵
            if self._ready and not force and version == self._version:
                return self
            ids, blobs, dims = self.store.vectors_all()
            if ids:
                dim = dims[0]
                mat = np.frombuffer(b"".join(blobs), dtype=np.float32).reshape(len(ids), dim)
                mat = mat / np.maximum(np.linalg.norm(mat, axis=1, keepdims=True), 1e-9)
                self.mat = mat
            else:
                self.mat = np.zeros((0, self.embedder.dim), dtype=np.float32)
            self.ids = ids
            self._version = version
            self._ready = True
            return self

    def search(self, query: str, k: int = 20) -> list[tuple[str, float]]:
        self.load()
        if not self.ids or self.mat.size == 0:
            return []
        q = self.embedder.embed([query])[0]
        n = float(np.linalg.norm(q))
        if n == 0:
            return []
        sims = self.mat @ (q / n)
        k = min(k, len(self.ids))
        top = np.argpartition(-sims, k - 1)[:k]
        top = top[np.argsort(-sims[top])]
        return [(self.ids[i], float(sims[i])) for i in top]
