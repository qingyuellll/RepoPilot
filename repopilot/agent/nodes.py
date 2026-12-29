"""七个节点：locate → plan → act → apply → verify → reflect → finalize。

三策略在这里的落点：
- ReWOO：`plan` 先产出 DAG（改哪几处 + 每步预期），提前暴露错误假设；
- ReAct：`act` 按观察结果动态选工具，只做只读探索并**提出**动作；
- Reflexion：`reflect` 只吃测试失败这一硬信号，重试增益可统计。

审计修复点：
1. 写操作从 `act` 拆到独立的 `apply` 节点。`act` 只提出 pending_action，
   人工审批闸卡在真正落盘之前，模型无法绕过审批直接改文件。
2. `locate` 只跑一次检索，文件定位与上下文打包复用同一批 Evidence。
3. token 结算读取 LLM 的真实 usage（线程局部 last_tokens），不再只看 prompt 估算。
4. `finalize` 用 `produces_patches` 判断模型能力，不靠名字字符串；不再把 issue 写成"事实"。
5. 预算检查覆盖每一步，策略判断使用显式集合。
"""
from __future__ import annotations

import hashlib
import json
import time
from typing import Any

from ..config import Settings
from ..constants import (APPLIED, APPLY_FAILED, RUN_FAILED, RUN_GAVE_UP, RUN_NO_CHANGE,
                         RUN_OK, RUN_UNAVAILABLE_LLM, TOOL_ERROR)
from ..indexer.graph import CodeGraph
from ..indexer.store import Store
from ..languages import group_paths_by_language, language_for_path, language_label
from ..memory.mem0_lite import Mem0Lite
from ..memory.memorybank import MemoryBank
from ..retriever.api import Retriever
from ..textutil import est_tokens
from ..tools import registry as tools_reg
from ..tools.impl import execute_lint, execute_test
from ..tools.registry import ToolContext
from ..tools.testcmd import detect_project, rel_worktree, resolve_test_command
from ..verification import diff_paths, diff_test_paths, judge
from . import prompts
from .llm import LLM
from .state import RepoState

WRITE_TOOLS = frozenset({"apply_patch", "create_file", "skill_apply_patch"})
REFLEXION_STRATEGIES = frozenset({"rewoo_react_reflexion", "react_reflexion", "reflexion"})
NO_PATCH_GIVE_UP_STREAK = 2
MAX_VERIFY_RETRIES = 2
OBSERVATION_LIMIT = 4000


class _NullSpan:
    """无 tracer 时的 span 占位：节点统一用 `with span as sp: sp.set(...)`。"""

    def set(self, **attrs: Any) -> None:
        return None


def _clip_observation(text: str, limit: int = OBSERVATION_LIMIT) -> str:
    """保留观察结果的头尾，中间标出省略量与精确读取方式。

    旧实现把整个观察截到 800 字符，模型第 2 轮才看到失败行；这里把窗口放到
    4000 字符，并明确告诉模型用 read_range 取更窄的区间。
    """
    text = text.replace("\r\n", "\n")
    if len(text) <= limit:
        return text
    head = limit // 2
    tail = limit - head
    dropped = len(text) - limit
    return (text[:head]
            + f"\n... [中间省略 {dropped} 字符；用 read_range 指定更窄的行区间] ...\n"
            + text[-tail:])


def _patch_files(patch: str) -> list[str]:
    return diff_paths(patch)[:40]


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

        return contextlib.nullcontext(_NullSpan())

    def tool_ctx(self, state: RepoState) -> ToolContext:
        return ToolContext(
            settings=self.s, store=self.store, graph=self.graph, sandbox=self.sandbox,
            retriever=self.retriever, memory=self.memory,
            worktree=getattr(self.sandbox, "repo_dir", None) or getattr(self.sandbox, "worktree", None),
            state={"test_runs": state.get("test_runs", [])},
            emit=self.emit, run_id=state.get("run_id", ""),
        )

    def _budget_exceeded(self, state: RepoState) -> str | None:
        if state.get("steps", 0) >= self.s.max_steps:
            return f"steps 超限 ({self.s.max_steps})"
        if state.get("tokens", 0) >= self.s.max_tokens:
            return f"tokens 超限 ({self.s.max_tokens})"
        if time.time() - state.get("started_at", time.time()) > self.s.wall_clock_s:
            return f"wall clock 超限 ({self.s.wall_clock_s}s)"
        return None

    def _charge(self, state: RepoState, fallback_text: str = "") -> int:
        """结算一次节点用量的 token。

        紧跟在 LLM 调用后的结算消费模型返回的真实 usage；没有待结算的 LLM 用量时
        （例如纯读取、验证节点）按文本长度估算。消费后清零保证同一次调用只计一次。
        """
        consume = getattr(self.llm, "consume_last_tokens", None)
        n = int(consume() or 0) if callable(consume) else 0
        if n <= 0:
            n = est_tokens(fallback_text or "")
        return state.get("tokens", 0) + n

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
            try:
                evs = self.retriever.search(state["issue"], k=24, routes=routes)
            except Exception as exc:  # noqa: BLE001 - 检索失败仍要给出可解释的空结果
                self.emit("warn", message=f"检索失败: {type(exc).__name__}: {exc}")
                evs = []
            files = self.retriever.files_from_evidence(evs, state["issue"], top_files=5)
            context, _used = self.retriever.context_from_evidence(evs)

            memory_text = self.memory.render(state["issue"], k=3)
            facts_text = self.facts.render(state["issue"], k=4)
            memory_block = "\n".join(filter(None, [memory_text, facts_text]))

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

            groups = group_paths_by_language(f.file for f in files)
            languages = list(groups)
            language_notes: list[str] = []
            ctx = self.tool_ctx(state)
            test_plan: dict = {}
            try:
                tc = resolve_test_command(ctx, state.get("test_cmd") or "")
                test_plan = {"argv": list(tc.argv), "cwd": tc.cwd, "runner": tc.runner,
                             "lang": tc.lang, "base": tc.base}
            except ValueError:
                test_plan = {}
            for lang, paths in groups.items():
                try:
                    layout = detect_project(ctx, paths[0])
                except Exception as exc:  # noqa: BLE001 - 构建系统探测失败不影响定位
                    self.emit("warn", message=f"构建系统探测失败({lang}): {exc}")
                    layout = None
                if layout is not None and layout.runner:
                    language_notes.append(
                        f"{language_label(lang)}: 测试 runner={layout.runner}，"
                        f"构建目录={rel_worktree(ctx, layout.base)}")
                else:
                    language_notes.append(
                        f"{language_label(lang)}: 候选文件 {len(paths)} 个，未找到构建文件")
            if languages:
                self.emit("languages", languages=languages, groups=groups,
                          notes=language_notes)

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
                "test_plan": test_plan,
                "languages": languages,
                "language_groups": groups,
                "language_notes": language_notes,
                "context_tokens": est_tokens(context) + est_tokens(memory_block),
                "tokens": self._charge(state, context + memory_block),
                "memory_used": [ln[:80] for ln in memory_text.splitlines()][:4],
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

            if "rewoo" not in (state.get("strategy") or "rewoo_react_reflexion"):
                # 纯 ReAct 对照：不做计划，直接进执行
                focus = files[0] if files else ""
                plan = {"root_cause": "(react 模式，无计划)", "steps": [
                    {"id": 1, "file": focus, "lang": language_for_path(focus) or "",
                     "intent": "边看边改", "expect": "定位到可疑行"}]}
            else:
                prompt = prompts.plan_prompt(state["issue"], context, memory, files,
                                             state.get("language_groups") or {},
                                             state.get("language_notes") or [])
                data = self.llm.json(prompt, prompts.PLAN_SYSTEM)
                tokens = self._charge(state, prompt)
                steps = data.get("steps") or [
                    {"id": i + 1, "file": f, "intent": "阅读并定位可疑逻辑", "expect": "定位到具体行"}
                    for i, f in enumerate(files[:3])
                ]
                for step in steps:
                    if isinstance(step, dict) and not step.get("lang") and step.get("file"):
                        step["lang"] = language_for_path(step["file"]) or ""
                plan = {"root_cause": data.get("root_cause", ""), "steps": steps}

            sp.set(steps=len(plan["steps"]))
            self.emit("plan", plan=plan)
            # 上下文只服务规划；计划节点结束后清空，checkpoint 只保留结论。
            return {"stage": "act", "plan": plan, "step_idx": 0, "tokens": tokens,
                    "_context": "", "_memory_block": ""}

    # ---------------- ③ 执行（ReAct，读取 + 提出写操作） ----------------
    def _focus_file(self, state: RepoState, step_idx: int) -> str:
        """本轮补丁的目标文件：优先取当前计划步骤，其次取排名最高的候选文件。"""
        steps = (state.get("plan") or {}).get("steps") or []
        if steps:
            idx = min(max(step_idx, 0), len(steps) - 1)
            for i in (idx, 0):
                raw = steps[i].get("file") if isinstance(steps[i], dict) else ""
                if raw:
                    return str(raw)
        candidates = state.get("candidates") or []
        return str(candidates[0].get("file", "")) if candidates else ""

    def _focus_lang(self, state: RepoState, step_idx: int) -> str:
        """当前步骤的目标语言：计划步骤标注 > 目标文件扩展名 > 候选语言列表。"""
        steps = (state.get("plan") or {}).get("steps") or []
        if steps:
            idx = min(max(step_idx, 0), len(steps) - 1)
            for i in (idx, 0):
                step = steps[i] if isinstance(steps[i], dict) else {}
                lang = str(step.get("lang") or "")
                if not lang and step.get("file"):
                    lang = language_for_path(str(step["file"])) or ""
                if lang:
                    return lang
        focus = self._focus_file(state, step_idx)
        return language_for_path(focus) or ((state.get("languages") or [""])[0])

    def act(self, state: RepoState) -> dict:
        with self._span("agent.act", step=state.get("steps", 0)) as sp:
            self.emit("stage", stage="act")
            reason = self._budget_exceeded(state)
            if reason:
                sp.set(skipped=reason)
                return {"stage": "finalize", "notes": [f"预算耗尽: {reason}"],
                        "give_up": f"预算耗尽: {reason}",
                        "pending_action": {}, "pending_action_id": "",
                        "pending_patch": "", "pending_files": []}

            ctx = self.tool_ctx(state)
            # 写工具也进入描述：模型必须看见 apply_patch 的 schema，才会提出补丁。
            tools = tools_reg.select_tools("act", extra=sorted(WRITE_TOOLS))
            available = {t.name for t in tools}
            tools_desc = "\n".join(f"- {t.name}({', '.join(t.params)}): {t.description}" for t in tools)
            observations = state.get("scratchpad", [])[-6:]
            streak = state.get("no_patch_streak", 0)
            step_idx = state.get("step_idx", 0)
            plan_steps = (state.get("plan") or {}).get("steps") or []
            lang = self._focus_lang(state, step_idx)
            prompt = prompts.act_prompt(
                state["issue"], state.get("plan", {}), tools_desc, observations,
                state.get("notes", []),
                step_idx=step_idx, step_count=max(len(plan_steps), 1),
                no_patch_streak=streak,
                focus_file=self._focus_file(state, step_idx),
                language=lang,
            )
            data = self.llm.json(prompt, prompts.ACT_SYSTEM)

            new_obs: list[str] = []
            calls: list[dict] = []
            pending: dict = {}

            patch_text = str(data.get("patch") or "")
            if patch_text.strip():
                pending = {"kind": "patch", "patch": patch_text, "lang": lang}
                new_obs.append("(已提出补丁，等待 apply 节点落盘)")
                calls.append({"tool": "apply_patch", "proposed": True, "language": lang})
                self.emit("proposed", kind="patch", preview=patch_text[:500], language=lang)
            elif data.get("tool"):
                name = str(data["tool"])
                args = {k: v for k, v in (data.get("args") or {}).items() if k != "?"}
                if name in WRITE_TOOLS:
                    pending = {"kind": "tool", "tool": name, "args": args, "lang": lang}
                    new_obs.append(f"(已提出写操作 {name}，等待 apply 节点执行)")
                    calls.append({"tool": name, "proposed": True, "language": lang})
                    self.emit("proposed", kind="tool", tool=name, args=args, language=lang)
                elif name in tools_reg.TOOLS and name in available:
                    out = tools_reg.TOOLS[name](ctx, **args)
                    new_obs.append(f"{name} -> {_clip_observation(out)}")
                    calls.append({"tool": name, "ok": not out.startswith(TOOL_ERROR),
                                  "language": lang})
                    self.emit("tool", name=name, args=args, preview=out[:300], language=lang)
                else:
                    out = f"{TOOL_ERROR} 当前阶段不可用工具 {name}"
                    new_obs.append(out)
                    calls.append({"tool": name, "ok": False, "language": lang})
            else:
                # 无 LLM / 模型没给动作：第一轮做一次确定性探测，保证轨迹可解释
                top = (state.get("candidates") or [{}])[0].get("file")
                if top and step_idx == 0:
                    out = tools_reg.TOOLS["read_range"](ctx, path=top, start=1, end=120)
                    new_obs.append(f"read_range({top}) -> {_clip_observation(out)}")
                    calls.append({"tool": "read_range", "ok": True, "language": lang})
                else:
                    new_obs.append("(本轮没有提出写操作)")

            pending_id = ""
            if pending:
                pending_id = hashlib.sha1(
                    json.dumps(pending, sort_keys=True, ensure_ascii=False).encode("utf-8")
                ).hexdigest()[:16]
            new_streak = 0 if pending else streak + 1
            give_up = ""
            if not pending and new_streak >= NO_PATCH_GIVE_UP_STREAK:
                give_up = f"连续 {new_streak} 轮 act 没有提出写操作"
            stage = "apply" if pending else ("finalize" if give_up else "reflect")
            sp.set(calls=len(calls), proposed=bool(pending), streak=new_streak)
            return {
                "stage": stage,
                "steps": state.get("steps", 0) + 1,
                "step_idx": step_idx + 1,
                "scratchpad": new_obs,
                "tool_calls": calls,
                "tokens": self._charge(state, prompt),
                "pending_action": pending,
                "pending_actions": [pending] if pending else [],
                "pending_action_id": pending_id,
                "pending_patch": pending.get("patch", "") if pending else "",
                "pending_files": _patch_files(pending.get("patch", "")) if pending else [],
                "apply_error": "",
                "no_patch_streak": new_streak,
                "give_up": give_up,
            }

    # ---------------- ④ 落盘（唯一写节点） ----------------
    def _apply_one(self, ctx: ToolContext, action: dict) -> tuple[str, str, bool]:
        """执行一个写动作；返回 (工具名, 工具输出, 是否成功)。"""
        if action.get("kind") == "patch":
            tool_name = "apply_patch"
            out = tools_reg.TOOLS["apply_patch"](ctx, patch=action.get("patch", ""))
        else:
            tool_name = str(action.get("tool", ""))
            args = action.get("args") or {}
            if tool_name not in WRITE_TOOLS:
                out = f"{APPLY_FAILED} apply 节点拒绝执行非写工具 {tool_name}"
            elif tool_name == "apply_patch":
                out = tools_reg.TOOLS["apply_patch"](ctx, **args)
            else:
                out = tools_reg.TOOLS[tool_name](ctx, **args)
        ok = out.startswith(APPLIED) or out.startswith("[created]")
        return tool_name, out, ok

    def apply(self, state: RepoState) -> dict:
        with self._span("agent.apply", action=state.get("pending_action_id", "")) as sp:
            self.emit("stage", stage="apply")
            action = state.get("pending_action") or {}
            actions = state.get("pending_actions") or ([action] if action else [])
            if not actions:
                sp.set(skipped="无待执行动作")
                return {"stage": "reflect", "pending_action": {}, "pending_actions": [],
                        "pending_action_id": "", "pending_patch": "", "pending_files": [],
                        "give_up": "apply 节点收到空动作"}

            ctx = self.tool_ctx(state)
            calls: list[dict] = []
            outputs: list[str] = []
            failures: list[str] = []
            for current in actions:
                tool_name, out, ok = self._apply_one(ctx, current)
                self.emit("tool", name=tool_name, ok=ok, preview=out[:400],
                          language=current.get("lang", ""))
                calls.append({"tool": tool_name, "ok": ok, "language": current.get("lang", "")})
                outputs.append(out[:1000])
                if not ok:
                    failures.append(out[:600])
                    break

            diff = getattr(self.sandbox, "diff", lambda: "")() or ""
            ok_all = not failures
            if ok_all and not diff.strip():
                ok_all = False
                failures.append(f"{APPLY_FAILED} 补丁应用后 worktree 没有产生改动")
            sp.set(ok=ok_all, actions=len(actions), patch_bytes=len(diff),
                   error="" if ok_all else failures[0][:200])
            result = {
                "stage": "verify" if ok_all else "reflect",
                "patch": diff,
                "pending_action": {},
                "pending_actions": [],
                "pending_action_id": "",
                "pending_patch": "",
                "pending_files": [],
                "tool_calls": calls,
                "scratchpad": outputs,
                "apply_error": "" if ok_all else failures[0][:600],
                "no_patch_streak": 0 if ok_all else state.get("no_patch_streak", 0),
                "give_up": "" if ok_all else state.get("give_up", ""),
            }
            if not ok_all:
                result["notes"] = [f"补丁应用失败: {failures[0][:200]}"]
            return result

    # ---------------- ⑤ 验证 ----------------
    def evaluate_patch(self, state: RepoState) -> dict[str, Any]:
        """执行测试并判定补丁：单 agent 的 verify 与团队评审共用同一份判定逻辑。

        返回 {ok, reason, kind, log, diff}；无构建系统时以编译/静态检查作为判据。
        """
        ctx = self.tool_ctx(state)
        result = execute_test(ctx, state.get("test_cmd") or None,
                              plan=state.get("test_plan") or None)
        if result.kind == "unavailable" and not result.runner:
            # 基线仓库没有可识别的测试构建文件：改用编译/静态检查作为判据
            result = execute_lint(ctx)
        ok, reason = judge(result)
        kind = getattr(result, "kind", "unknown")
        log_text = result.summary(6000)
        if reason:
            log_text = f"{reason}\n{log_text}"
        diff = getattr(self.sandbox, "diff", lambda: "")() or ""
        changed_tests = diff_test_paths(diff)
        if ok and changed_tests:
            ok = False
            reason = "补丁包含测试基线文件改动: " + ", ".join(changed_tests[:3])
            log_text = f"{reason}\n{log_text}"
        return {"ok": ok, "reason": reason, "kind": kind, "log": log_text, "diff": diff}

    def verify(self, state: RepoState) -> dict:
        with self._span("agent.verify") as sp:
            self.emit("stage", stage="verify")
            outcome = self.evaluate_patch(state)
            ok, kind, log_text = outcome["ok"], outcome["kind"], outcome["log"]
            self.emit("verify", ok=ok, kind=kind, log=log_text[:1200])
            sp.set(ok=ok, kind=kind)
            run_info = {"log": log_text[:8000], "ok": ok, "kind": kind}
            if outcome["reason"]:
                run_info["reason"] = outcome["reason"]
            return {"last_test_ok": ok,
                    "test_runs": [run_info],
                    "patch": outcome["diff"],
                    "tokens": self._charge(state, log_text)}

    # ---------------- ⑥ 反思（Reflexion） ----------------
    def reflect(self, state: RepoState) -> dict:
        with self._span("agent.reflect", retry=state.get("retries", 0)) as sp:
            self.emit("stage", stage="reflect")
            log = ""
            if state.get("test_runs"):
                log = state["test_runs"][-1].get("log", "")
            actions = [f"{c.get('tool')} ok={c.get('ok')} proposed={c.get('proposed')}"
                       for c in state.get("tool_calls", [])[-8:]]
            prompt = prompts.reflect_prompt(
                state["issue"], log, state.get("plan", {}),
                actions=actions, observations=state.get("scratchpad", [])[-6:],
                prev_notes=state.get("notes", [])[-4:],
                apply_error=state.get("apply_error", ""),
                languages=state.get("languages") or [],
            )
            data = self.llm.json(prompt, prompts.REFLECT_SYSTEM)

            notes: list[str] = []
            if data.get("diagnosis"):
                notes.append(f"诊断: {data['diagnosis']}")
            if data.get("next_check"):
                notes.append(f"下一步: {data['next_check']}")
            if data.get("patch_hint"):
                notes.append(f"补丁方向: {data['patch_hint']}")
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
                    "tokens": self._charge(state, prompt)}

    # ---------------- ⑦ 收尾 ----------------
    def finalize(self, state: RepoState) -> dict:
        with self._span("agent.finalize") as sp:
            self.emit("stage", stage="finalize")
            patch = getattr(self.sandbox, "diff", lambda: "")() or state.get("patch", "")
            tested_ok = state.get("last_test_ok")
            llm_ready = bool(getattr(self.llm, "produces_patches", False))
            reason = ""
            changed_tests = diff_test_paths(patch)

            if changed_tests:
                status = RUN_FAILED
                reason = "补丁包含测试基线文件改动: " + ", ".join(changed_tests[:3])
            elif patch and tested_ok:
                status = RUN_OK
                self.memory.write(
                    f"{state['issue'][:100]} 的修复模式: 改动集中在 "
                    f"{', '.join(c['file'] for c in state.get('candidates', [])[:2])}", kind="pitfall",
                    tags="success")
            elif patch:
                status = RUN_FAILED
                reason = "补丁已落盘，验证未通过"
            elif state.get("apply_error"):
                status = RUN_FAILED
                reason = state.get("apply_error", "")
            elif not llm_ready:
                status = RUN_UNAVAILABLE_LLM      # 未接模型：链路跑通，但不是修复结果
            elif tested_ok:
                status = RUN_NO_CHANGE            # 未改动，验证目标本身通过
            elif state.get("give_up"):
                status = RUN_GAVE_UP
                reason = state.get("give_up", "")
            else:
                status = RUN_FAILED
                reason = "没有产出补丁"

            sp.set(status=status, patch_bytes=len(patch))
            self.emit("done", status=status, patch=patch[:4000], llm_ready=llm_ready,
                      reason=reason)
            return {"stage": "finalize", "patch": patch, "status": status,
                    "steps": state.get("steps", 0), "error": reason}

    # ---------------- 条件边 ----------------
    def route_after_act(self, state: RepoState) -> str:
        if state.get("pending_actions") or state.get("pending_action"):
            return "apply"
        if state.get("give_up"):
            return "finalize"
        return "reflect"

    def route_after_apply(self, state: RepoState) -> str:
        if not state.get("apply_error"):
            return "verify"
        if state.get("retries", 0) >= MAX_VERIFY_RETRIES:
            return "finalize"
        return "reflect"

    def route_after_verify(self, state: RepoState) -> str:
        if state.get("last_test_ok"):
            return "finalize"
        if self._budget_exceeded(state):
            return "finalize"
        if state.get("retries", 0) >= MAX_VERIFY_RETRIES:
            return "finalize"
        strategy = state.get("strategy") or "rewoo_react_reflexion"
        if strategy in REFLEXION_STRATEGIES:
            return "reflect"
        return "finalize"
