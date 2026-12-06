"""符号精确召回：issue 里出现的函数名/类名/文件路径直接命中。

这一路看起来"不智能"，但它是四个路由里命中精度最高的一路——
报错栈里的函数名、issue 里 backtick 包起来的标识符，全都是强信号。
所有把这一路砍掉的项目，最后都会在"定位"这个指标上吃亏。
"""
from __future__ import annotations

import re

from ..indexer.store import Store
from ..languages import is_source_file, source_extensions
from ..textutil import tokenize

IDENT = re.compile(r"`([^`\n]{2,80})`")
QUALIFIED = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)+)\b")
CAMEL = re.compile(r"\b([A-Z][a-z0-9]+(?:[A-Z][a-z0-9]+)+)\b")
SNAKE = re.compile(r"\b([a-z][a-z0-9]*(?:_[a-z0-9]+)+)\b")
_EXT_PATTERN = "|".join(re.escape(ext.lstrip(".")) for ext in source_extensions())
FILEPATH = re.compile(rf"\b([A-Za-z0-9_./-]+\.(?:{_EXT_PATTERN}))\b")


def extract_identifiers(query: str) -> tuple[list[str], list[str]]:
    names: list[str] = []
    files: list[str] = []
    for m in IDENT.finditer(query):
        frag = m.group(1).strip()
        if is_source_file(frag):
            files.append(frag)
        else:
            names.append(frag.split("(")[0].strip())
    for rx in (QUALIFIED, CAMEL, SNAKE):
        names.extend(m.group(1) for m in rx.finditer(query))
    files.extend(m.group(1) for m in FILEPATH.finditer(query))
    # 去重保序
    seen: set[str] = set()
    uniq = [n for n in names if not (n in seen or seen.add(n))]
    return uniq[:24], list(dict.fromkeys(files))[:8]


class SymbolRoute:
    name = "symbol"

    def __init__(self, store: Store) -> None:
        self.store = store

    def search(self, query: str, k: int = 10) -> list[tuple[str, float, str]]:
        if k <= 0:
            return []
        names, files = extract_identifiers(query)
        scored: dict[str, float] = {}
        reasons: dict[str, str] = {}
        hits: list[tuple[str, float, str]] = []      # (symbol_id, 分数, 原因)

        for path in files:
            for row in self.store.chunks_by_file(path):
                scored[row["id"]] = max(scored.get(row["id"], 0.0), 1.2)
                reasons[row["id"]] = f"路径命中 {path}"

        for name in names:
            short = name.split(".")[-1]
            exact = self.store.symbols_by_name(short, limit=8)
            for row in exact:
                conf = 1.0 if row["qualname"] == name else 0.85
                hits.append((row["id"], conf, f"符号精确命中 {row['qualname']}"))
            if not exact and len(short) >= 3:
                for row in self.store.symbols_like(short, limit=5):
                    hits.append((row["id"], 0.45, f"符号模糊命中 {row['qualname']}"))

        # 词典匹配：issue 里的裸标识符常常不带反引号（如 checkout(100,'vip')），
        # 纯正则抓不到，但切开词之后去符号表里查一下就能命中——这一路是精度的主要来源
        toks = [t for t in dict.fromkeys(tokenize(query)) if t.isalpha() and len(t) >= 4][:24]
        for tok in toks:
            for row in self.store.symbols_by_name(tok, limit=3):
                hits.append((row["id"], 0.7, f"词典命中 {row['qualname']}"))

        if hits:
            chunk_map = self.store.chunk_map_by_symbols(list(dict.fromkeys(sid for sid, _, _ in hits)))
            for sid, conf, why in hits:
                for cid in chunk_map.get(sid, []):
                    scored[cid] = max(scored.get(cid, 0.0), conf)
                    reasons.setdefault(cid, why)

        ranked = sorted(scored.items(), key=lambda kv: -kv[1])[:k]
        return [(cid, s, reasons.get(cid, "")) for cid, s in ranked]
