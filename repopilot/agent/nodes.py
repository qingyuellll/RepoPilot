"""六个节点：locate → plan → act → verify → reflect → finalize。

三策略在这里的落点（面试必须能讲清的分工）：
- **ReWOO**：`plan` 节点先产出 DAG（改哪几处 + 每步预期），省钱且能提前暴露错误假设；
- **ReAct**：`act` 节点按观察结果动态选工具，负责"边看边改"；
- **Reflexion**：`reflect` 节点只吃测试失败这一个**硬信号**，
  绝不接受"模型觉得自己可能错了"这种不可测触发条件——否则重试增益无法统计。
"""
from __future__ import annotations

import json
import time
from typing import Any

from ..config import Settings
from ..constants import APPLIED, RUN_FAILED, RUN_NO_CHANGE, RUN_OK, RUN_UNAVAILABLE_LLM, TOOL_ERROR
from ..indexer.graph import CodeGraph
from ..indexer.store import Store
from ..memory.mem0_lite import Mem0Lite
from ..memory.memorybank import MemoryBank
from ..retriever.api import Retriever
from ..textutil import est_tokens
from ..tools import registry as tools_reg
from ..tools.impl import execute_lint, execute_test
from ..tools.registry import ToolContext
from . import prompts
from .llm import LLM
from .state import RepoState


class AgentRuntime:
    def __init__(self, settings: Settings, store: Store, retriever: Retriever, llm: LLM,
                 graph: CodeGraph, sandbox, memory: MemoryBank, facts: Mem0Lite,
                 tracer=None, runner=None) -> None:
        self.s = settings
        self.store = store
        self.retriever = retriever
        self.llm = llm
        self.graph = graph
        self.sandbox = sandbox
        self.memory = memory
        self.facts = facts
        self.tracer = tracer
        self.runner = runner          # 由 api/graph 注入的事件回调 (type, payload)

    # ---------------- 辅助 ----------------
    def emit(self, type_: str, **payload: Any) -> None:
        if self.runner:
            self.runner(type_, payload)

    def _span(self, name: str, **attrs):
        if self.tracer:
            return self.tracer.span(name, **attrs)
        import contextlib

        return contextlib.nullcontext()

    def tool_ctx(self, state: RepoState) -> ToolContext:
        return ToolContext(
            settings=self.s, store=self.store, graph=self.graph, sandbox=self.sandbox,
            retriever=self.retriever, memory=self.memory,
            worktree=getattr(self.sandbox, "worktree", None),
            state={"test_runs": state.get("test_runs", [])},
            emit=self.emit,
        )

    def _budget_exceeded(self, state: RepoState) -> str | None:
        if state.get("steps", 0) >= self.s.max_steps:
            return f"steps 超限 ({self.s.max_steps})"
        if state.get("tokens", 0) >= self.s.max_tokens:
            return f"tokens 超限 ({self.s.max_tokens})"
        if time.time() - state.get("started_at", time.time()) > self.s.wall_clock_s:
            return f"wall clock 超限 ({self.s.wall_clock_s}s)"
        return None

    def _add_tokens(self, state: RepoState, text: str) -> int:
        return state.get("tokens", 0) + est_tokens(text or "")

    # ---------------- ① 定位 ----------------
    def locate(self, state: RepoState) -> dict:
        with self._span("agent.locate", issue=state["issue"][:120]) as sp:
            self.emit("stage", stage="locate")
            try:
                rep = self.retriever.ensure_index()
                self.emit("index", **rep.as_dict())
            except Exception as exc:  # noqa: BLE001
                self.emit("warn", message=f"索引不可用: {exc}")

            routes = tuple(state.get("routes") or ("symbol", "bm25", "vector", "graph"))
            evs = self.retriever.search(state["issue"], k=12, routes=routes)
            files = self.retriever.locate(state["issue"], top_files=5, routes=routes)
            context, used = self.retriever.context(state["issue"], routes=routes)

            memory_block = "\n".join(filter(None, [
                self.memory.render(state["issue"], k=3),
                self.facts.render(state["issue"], k=4),
            ]))

            sbfl_lines: list[str] = []
            if state.get("test_cmd"):
                try:
                    out = tools_reg.TOOLS["sbfl_rank"](self.tool_ctx(state),
                                                       test_target=state.get("test_cmd") or None)
                    sbfl_lines = [ln.strip() for ln in out.splitlines() if ln.strip().startswith(tuple("0123456789"))][:8]
                    if sbfl_lines:
                        self.emit("sbfl", lines=sbfl_lines)
                except Exception as exc:  # noqa: BLE001
                    self.emit("warn", message=f"SBFL 失败: {exc}")

            sp.set(files=[f.file for f in files], evidence=len(evs), tokens=est_tokens(context))
            for ev in evs[:8]:
                self.emit("evidence", **ev.as_dict())
            for f in files:
                self.emit("candidate", **f.as_dict())

            return {
                "stage": "plan",
                "candidates": [f.as_dict() for f in files],
                "evidence": [e.as_dict() for e in evs],
                "sbfl": sbfl_lines,
                "context_tokens": est_tokens(context) + est_tokens(memory_block),
                "tokens": self._add_tokens(state, context + memory_block),
                "memory_used": [b[:80] for b in (self.memory.render(state["issue"], k=2) or "").splitlines()][:4],
                "index_version": self.store.get_meta("index_version") or "",
                "llm": getattr(self.llm, "name", "scripted"),
                "status": "running",
                "_context": context,
                "_memory_block": memory_block,
            }

    # ---------------- ② 规划（ReWOO） ----------------
    def plan(self, state: RepoState) -> dict:
        with self._span("agent.plan", strategy=state.get("strategy")) as sp:
            self.emit("stage", stage="plan")
            files = [c["file"] for c in state.get("candidates", [])]
            context = (state.get("_context") or "")[:6000]
            memory = state.get("_memory_block") or ""
            tokens = state.get("tokens", 0)

            if "rewoo" not in state.get("strategy", "rewoo_react_reflexion"):
                # 纯 ReAct 对照：不做计划，直接进执行，避免和 ReWOO 组混在一起
                plan = {"root_cause": "(react 模式，无计划)", "steps": [
                    {"id": 1, "file": files[0] if files else "", "intent": "边看边改", "expect": "定位到可疑行"}]}
            else:
                prompt = prompts.plan_prompt(state["issue"], context, memory, files)
                data = self.llm.json(prompt, prompts.PLAN_SYSTEM)
                tokens += est_tokens(prompt)
                steps = data.get("steps") or [
                    {"id": i + 1, "file": f, "intent": "阅读并定位可疑逻辑", "expect": "定位到具体行"}
                    for i, f in enumerate(files[:3])
                ]
                plan = {"root_cause": data.get("root_cause", ""), "steps": steps}

            sp.set(steps=len(plan["steps"]))
            self.emit("plan", plan=plan)
            return {"stage": "act", "plan": plan, "step_idx": 0, "tokens": tokens}

    # ---------------- ③ 执行（ReAct） ----------------
    def act(self, state: RepoState) -> dict:
        with self._span("agent.act", step=state.get("steps", 0)) as sp:
            self.emit("stage", stage="act")
            reason = self._budget_exceeded(state)
            if reason:
                sp.set(skipped=reason)
                return {"stage": "verify", "notes": [f"预算耗尽: {reason}"]}

            ctx = self.tool_ctx(state)
            tools = tools_reg.select_tools("act")
            tools_desc = "\n".join(f"- {t.name}({', '.join(t.params)}): {t.description}" for t in tools)
            observations = state.get("scratchpad", [])[-6:]
            prompt = prompts.act_prompt(state["issue"], state.get("plan", {}), tools_desc,
                                        observations, state.get("notes", []))
            data = self.llm.json(prompt, prompts.ACT_SYSTEM)

            new_obs: list[str] = []
            calls: list[dict] = []
            patch_applied = False

            if data.get("patch"):
                out = tools_reg.TOOLS["apply_patch"](ctx, patch=data["patch"])
                new_obs.append(out)
                applied = out.startswith(APPLIED)
                calls.append({"tool": "apply_patch", "ok": applied})
                patch_applied = applied
            elif data.get("tool"):
                name = data["tool"]
                args = {k: v for k, v in (data.get("args") or {}).items() if k != "?"}
                if name in tools_reg.TOOLS:
                    out = tools_reg.TOOLS[name](ctx, **args)
                else:
                    out = f"{TOOL_ERROR} 未注册工具 {name}"
                new_obs.append(f"{name} -> {out[:800]}")
                calls.append({"tool": name, "ok": not out.startswith(TOOL_ERROR)})
                self.emit("tool", name=name, args=args, preview=out[:300])
            else:
                # 无 LLM / 模型没给动作：做一次确定性探测，保证轨迹可解释
                top = (state.get("candidates") or [{}])[0].get("file")
                if top and state.get("step_idx", 0) == 0:
                    out = tools_reg.TOOLS["read_range"](ctx, path=top, start=1, end=60)
                    new_obs.append(f"read_range({top}) -> {out[:600]}")
                    calls.append({"tool": "read_range", "ok": True})
                else:
                    new_obs.append("(无动作：模型未给出工具调用或补丁)")

            sp.set(calls=len(calls), patch=patch_applied)
            return {
                "stage": "verify",
                "steps": state.get("steps", 0) + 1,
                "step_idx": state.get("step_idx", 0) + 1,
                "scratchpad": new_obs,
                "tool_calls": calls,
                "tokens": self._add_tokens(state, prompt),
            }

    # ---------------- ④ 验证 ----------------
    def verify(self, state: RepoState) -> dict:
        with self._span("agent.verify") as sp:
            self.emit("stage", stage="verify")
            if state.get("test_cmd"):
                result = execute_test(self.tool_ctx(state), state.get("test_cmd"))
            else:
                result = execute_lint(self.tool_ctx(state))
            ok = result.ok
            log_text = result.summary()
            self.emit("verify", ok=ok, log=log_text[:1200])
            sp.set(ok=ok)
            return {"last_test_ok": ok, "test_runs": [{"log": log_text[:4000], "ok": ok}],
                    "patch": getattr(self.sandbox, "diff", lambda: "")() or "",
                    "tokens": self._add_tokens(state, log_text)}

    # ---------------- ⑤ 反思（Reflexion） ----------------
    def reflect(self, state: RepoState) -> dict:
        with self._span("agent.reflect", retry=state.get("retries", 0)) as sp:
            self.emit("stage", stage="reflect")
            log = ""
            if state.get("test_runs"):
                log = state["test_runs"][-1].get("log", "")
            prompt = prompts.reflect_prompt(state["issue"], log, state.get("plan", {}))
            data = self.llm.json(prompt, prompts.REFLECT_SYSTEM)

            notes: list[str] = []
            if data.get("diagnosis"):
                notes.append(f"诊断: {data['diagnosis']}")
            if data.get("next_check"):
                notes.append(f"下一步: {data['next_check']}")
            if not notes:
                # 无 LLM：从失败日志里抽断言/错误行，仍然给出可执行线索
                lines = [ln.strip()[:160] for ln in log.splitlines()
                         if any(k in ln for k in ("Error", "assert", "FAILED", "E   "))][:4]
                notes = ["(脚本化复盘) 失败信号: " + (lines[0] if lines else "无明确失败行")]
                notes += [f"  线索: {ln}" for ln in lines[1:3]]

            self.memory.write(
                f"[{state.get('run_id')}] {state['issue'][:80]} → {notes[0][:120]}", kind="episode",
                tags="reflect")
            sp.set(notes=len(notes))
            return {"notes": notes, "retries": state.get("retries", 0) + 1,
                    "tokens": self._add_tokens(state, prompt)}

    # ---------------- ⑥ 收尾 ----------------
    def finalize(self, state: RepoState) -> dict:
        with self._span("agent.finalize") as sp:
            self.emit("stage", stage="finalize")
            patch = getattr(self.sandbox, "diff", lambda: "")() or state.get("patch", "")
            ok = bool(state.get("last_test_ok"))
            llm_ready = getattr(self.llm, "name", "scripted") != "scripted"

            if ok and patch:
                status = RUN_OK
                self.memory.write(
                    f"{state['issue'][:100]} 的修复模式: 改动集中在 "
                    f"{', '.join(c['file'] for c in state.get('candidates', [])[:2])}", kind="pitfall",
                    tags="success")
            elif not llm_ready:
                status = RUN_UNAVAILABLE_LLM      # 未接模型：链路跑通，但不是修复结果
            elif not patch:
                status = RUN_NO_CHANGE
            else:
                status = RUN_FAILED
            self.facts.add(state["issue"], subject="repo")

            sp.set(status=status, patch_bytes=len(patch))
            self.emit("done", status=status, patch=patch[:4000], llm_ready=llm_ready)
            return {"stage": "finalize", "patch": patch, "status": status,
                    "steps": state.get("steps", 0)}

    # ---------------- 条件边 ----------------
    def route_after_verify(self, state: RepoState) -> str:
        if state.get("last_test_ok"):
            return "finalize"
        if self._budget_exceeded(state):
            return "finalize"
        if state.get("retries", 0) >= 2:
            return "finalize"
        if "reflexion" in state.get("strategy", "") or state.get("strategy") is None:
            return "reflect"
        return "finalize"
