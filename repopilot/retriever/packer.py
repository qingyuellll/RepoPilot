"""上下文打包：Aider 式"签名地图" + 预算感知裁剪。

竞品调研的直接结论（D4）：Aider 用 1k token 覆盖全仓，
靠的不是把代码塞进去，而是**只塞签名**。RepoPilot 用两层：
  layer-1 签名地图：告诉模型"这个仓库有哪些能力、在哪"（≈1.2k token）
  layer-2 命中正文：只给真正相关的函数体（≈6k token）
这样即使仓库 20 万行，prompt 也不会爆。
"""
from __future__ import annotations

from ..indexer.store import Store
from ..textutil import clip, est_tokens
from .base import Evidence


class ContextPacker:
    def __init__(self, store: Store, map_budget: int = 1200, pack_budget: int = 6000) -> None:
        self.store = store
        self.map_budget = map_budget
        self.pack_budget = pack_budget

    def signature_map(self, files: list[str], budget: int | None = None) -> str:
        budget = self.map_budget if budget is None else max(0, budget)
        if budget == 0:
            return ""
        lines: list[str] = []
        used = 0
        for f in files:
            chunks = self.store.chunks_by_file(f)
            if not chunks:
                continue
            header = f"{f}:"
            block = [header]
            for ch in chunks:
                lines_of_text = ch["text"].splitlines()
                sig = (lines_of_text[0] if lines_of_text else "").strip()
                block.append(f"  ⋮ {sig[:110]}")
            block.append("  ⋮...")
            cost = est_tokens("\n".join(block))
            if used + cost > budget:
                lines.append(f"{f}: (签名省略，预算不足)")
                break
            lines.extend(block)
            used += cost
        return "\n".join(lines)

    def pack(self, evidence: list[Evidence], budget: int | None = None) -> tuple[str, list[Evidence]]:
        budget = self.pack_budget if budget is None else max(0, budget)
        if budget == 0:
            return "", []
        parts: list[str] = []
        used: list[Evidence] = []
        spent = 0
        for ev in evidence:
            header = f"### {ev.file}:{ev.start}-{ev.end}  [{ev.label}]  (route={ev.route})"
            body = ev.text or ""
            clipped = clip(body, 4000)
            cost = est_tokens(header + clipped)
            if spent + cost > budget:
                # 预算不够给全文，给首行签名（信息密度最高的一行）
                first = body.splitlines()[0] if body else ""
                stub = f"{header}\n    {first[:160]}\n    ⋮...(已截断，可用 read_range 取全文)"
                stub_cost = est_tokens(stub)
                if spent + stub_cost <= budget:
                    parts.append(stub)
                    spent += stub_cost
                continue
            parts.append(f"{header}\n{clipped}")
            used.append(ev)
            spent += cost
        return "\n\n".join(parts), used

    def render_map_block(self, files: list[str]) -> str:
        sig = self.signature_map(files)
        return f"<repo_map>\n{sig}\n</repo_map>" if sig else ""
