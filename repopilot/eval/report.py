"""报告生成：Markdown 表 + 手写 SVG 图（不依赖 matplotlib）。

为什么手写 SVG：消融图要嵌进 README 和前端看板，matplotlib 生成的 PNG 在
暗色/亮色主题下都会糊；SVG 直接跟随主题，还能被前端复用。
"""
from __future__ import annotations

import html
import json
import os
from pathlib import Path

PALETTE = ["#85B7EB", "#5DCAA5", "#FAC775", "#F0997B", "#AFA9EC", "#97C459"]


def bar_svg(title: str, labels: list[str], values: list[float],
            unit: str = "", width: int = 680, color: str = "#85B7EB") -> str:
    n = max(1, len(labels))
    row_h = 30
    top = 44
    height = top + n * row_h + 24
    label_w = 210
    bar_x = label_w + 16
    bar_max = width - bar_x - 60
    vmax = max(values) if values and max(values) > 0 else 1.0
    parts = [
        f'<svg viewBox="0 0 {width} {height}" width="100%" xmlns="http://www.w3.org/2000/svg" role="img">',
        f"<title>{html.escape(title)}</title>",
        f'<text x="0" y="20" font-size="14" font-weight="500" fill="#2C2C2A">{html.escape(title)}</text>',
    ]
    for i, (lab, val) in enumerate(zip(labels, values)):
        y = top + i * row_h
        w = max(2.0, bar_max * (val / vmax))
        parts.append(f'<text x="0" y="{y + 14}" font-size="11" fill="#5F5E5A">{html.escape(lab[:34])}</text>')
        parts.append(f'<rect x="{bar_x}" y="{y + 4}" width="{w:.1f}" height="16" rx="3" fill="{color}" opacity="0.85"/>')
        shown = f"{val:.3f}".rstrip("0").rstrip(".") if isinstance(val, float) else str(val)
        parts.append(f'<text x="{bar_x + w + 6:.1f}" y="{y + 16}" font-size="11" fill="#2C2C2A">'
                     f"{shown}{unit}</text>")
    parts.append("</svg>")
    return "\n".join(parts)


def table_md(headers: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(headers) + " |",
           "|" + "|".join(["---"] * len(headers)) + "|"]
    for r in rows:
        out.append("| " + " | ".join(str(c) for c in r) + " |")
    return "\n".join(out)


def write_report(out_dir: Path, payload: dict) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / "latest.json"
    tmp = target.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, target)          # 原子替换：并发读取不会看到半截 JSON

    md: list[str] = ["# RepoPilot 评测报告", "",
                     f"- 数据集：`{payload.get('dataset')}`，用例数：{payload.get('cases')}",
                     f"- 生成时间：{payload.get('generated_at')}", ""]

    ladder = payload.get("retrieval_ladder") or {}
    if ladder:
        names = list(ladder.keys())
        md += ["## 一、检索阶梯（定位命中率）", "",
               "每一级只加一路召回，看边际收益——这是判断「图到底有没有用」的唯一证据。"
               "hit@5 在小数据集上容易饱和（都是 1.0），所以同时看 hit@1 与 MRR。", ""]
        md.append(bar_svg("hit@1（第一名就命中）", names,
                          [ladder[n].get("hit@1", 0) for n in names], color=PALETTE[0]))
        md.append("")
        md.append(bar_svg("MRR（命中位置的倒数均值）", names,
                          [ladder[n].get("mrr", 0) for n in names], color=PALETTE[4]))
        md.append("")
        rows = [[n, f"{ladder[n].get('hit@1', 0):.3f}", f"{ladder[n].get('hit@3', 0):.3f}",
                 f"{ladder[n].get('hit@5', 0):.3f}", f"{ladder[n].get('mrr', 0):.3f}"] for n in names]
        md.append(table_md(["配置", "hit@1", "hit@3", "hit@5", "MRR"], rows))
        off = payload.get("rerank_off")
        if off:
            delta = (ladder[names[-1]].get("mrr", 0) - off.get("mrr", 0)) if names else 0
            md += ["", f"关闭重排（同配置）：hit@1 = **{off.get('hit@1', 0):.3f}**，"
                       f"MRR = {off.get('mrr', 0):.3f}，重排净收益 ΔMRR = **{delta:+.3f}**"]
            if abs(delta) < 1e-6:
                md += ["", "> Δ = 0 说明当前数据集太小（用例少、gold 太显式），"
                          "无法区分重排效果；换 20 条以上的真实 issue 才会有差异。"]
            md.append("")

    tools = payload.get("tool_routing") or {}
    if tools:
        md += ["## 二、工具级路由的长上下文收益", "",
               f"全量注入 {tools['all_tools']} 个工具的 schema 约 **{tools['all_tokens']} tokens**/轮；"
               "按 stage 路由后：", "",
               table_md(["stage", "工具数", "schema tokens", "相对全量节省"],
                        [[s, str(v["tools"]), str(v["tokens"]), f"{v['saving_vs_all'] * 100:.1f}%"]
                         for s, v in tools["by_stage"].items()]), ""]

    strat = payload.get("strategy") or {}
    if strat:
        names = list(strat.keys())
        md += ["## 三、三策略对比（端到端）", "",
               "ReAct / ReWOO / ReWOO+ReAct / +Reflexion，同数据同预算。", ""]
        md.append(bar_svg("pass@1（有测试通过才有分）", names,
                          [strat[n].get("pass@1") or 0 for n in names], color=PALETTE[1]))
        md.append("")
        rows = [[n, f"{(strat[n].get('pass@1') or 0):.3f}", str(strat[n].get("avg_steps")),
                 str(strat[n].get("avg_tokens"))] for n in names]
        md.append(table_md(["策略", "pass@1", "平均步数", "平均 tokens"], rows))
        md.append("")

    if payload.get("notes"):
        md += ["## 备注", ""] + [f"- {n}" for n in payload["notes"]]

    path = out_dir / "report.md"
    path.write_text("\n".join(md), encoding="utf-8")
    return path
