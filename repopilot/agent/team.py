"""Multi-Agent 团队协作：Supervisor + 四个专家，共享黑板，独立上下文。

multi-agent 对长上下文的价值不是"人多力量大"，而是**上下文隔离**：
1. 每个专家只看自己职责需要的输入（locator 看 issue，planner 看候选，coder 看计划，reviewer 看补丁+测试日志）；
2. 每个专家只拿自己会用的工具子集（schema token 更省、选择更准）；
3. 职责可归因（失败时知道是定位错、规划错还是编码错）；
4. 审批粒度（只在 apply 落盘前卡人工）。

与单 agent（graph.py）的关系：共用同一套 runtime / retriever / 工具 / 沙箱 / 记忆，
差别在于把一条流水线拆成由 Supervisor 显式路由的四个角色，各角色有自己的 system prompt 与工具子集。

corder 只提出 pending_action，写盘统一由 apply 节点执行——多 agent 也不能绕过审批。
"""
from __future__ import annotations

import hashlib
import json
from typing import Any

from ..constants import TOOL_ERROR
from ..languages import group_paths_by_language, language_for_path, language_label
from ..logging import get_logger
from ..tools import registry as tools_reg
from ..tools.impl import execute_lint, execute_test
from ..verification import diff_test_paths, judge
from . import prompts
from .nodes import WRITE_TOOLS, AgentRuntime, _clip_observation, _patch_files
from .state import RepoState

log = get_logger("repopilot.team")

ROLE_SYSTEM = {
    "locator": "你是定位专家。只负责找出该改的位置并给出置信度，绝不写代码。",
    "planner": "你是规划专家。只负责把定位结果拆成最小改动计划（ReWOO），绝不写代码。",
    "coder": "你是编码专家。只按计划提出最小补丁或写操作；落盘由 apply 节点完成，你只调用只读工具。",
    "reviewer": "你是评审专家。只验证补丁是否让测试通过；失败时给出可执行的复盘，绝不写代码。",
}

# 每个角色的工具子集：职责外的工具不给，降低选择面、省 schema token
ROLE_TOOLS = {
    "locator": ("search_repo", "read_range", "grep_symbol", "get_call_graph", "sbfl_rank"),
    "planner": (),
    "coder": ("read_range", "grep_symbol", "find_references", "get_call_graph", "get_diff"),
    "reviewer": ("run_test", "run_lint", "get_diff"),
}

_ROUTE = {"locate": "locator", "plan": "planner", "code": "coder",
          "apply": "apply", "verify": "reviewer", "review": "reviewer",
          "reflect": "reviewer", "done": "finalize"}
_ROLE_NODES = ("locator", "planner", "coder", "reviewer")


class TeamAgent:
    def __init__(self, runtime: AgentRuntime, max_coder_iters: int = 3) -> None:
        self.r = runtime
        self.max_coder_iters = max_coder_iters

    def _tools(self, role: str):
        return [tools_reg.TOOLS[n] for n in ROLE_TOOLS.get(role, ()) if n in tools_reg.TOOLS]

    # ---------------- Supervisor：显式路由 ----------------
    def supervisor(self, state: RepoState) -> dict:
        stage = state.get("stage", "locate")
        nxt = "finalize" if self.r._budget_exceeded(state) else _ROUTE.get(stage, "finalize")
        self.r.emit("handoff", role=nxt, stage=stage)
        return {"next": nxt, "role": nxt, "handoffs": [nxt]}

    # ---------------- 定位专家（复用单 agent 的定位，本身就是"只读"角色） ----------------
    def locator(self, state: RepoState) -> dict:
        return self.r.locate(state)

    # ---------------- 规划专家 ----------------
    def planner(self, state: RepoState) -> dict:
        with self.r._span("team.planner") as sp:
            self.r.emit("stage", stage="plan")
            files = [c["file"] for c in state.get("candidates", [])]
            groups = state.get("language_groups") or group_paths_by_language(files)
            context = (state.get("_context") or "")[:5000]
            prompt = prompts.plan_prompt(state["issue"], context,
                                         state.get("_memory_block", ""), files, groups,
                                         state.get("language_notes") or [])
            data = self.r.llm.json(prompt, ROLE_SYSTEM["planner"])
            steps = data.get("steps") or [
                {"id": i + 1, "file": f, "intent": "定位可疑逻辑", "expect": "定位到具体行"}
                for i, f in enumerate(files[:3])
            ]
            for step in steps:
                if isinstance(step, dict) and not step.get("lang") and step.get("file"):
                    step["lang"] = language_for_path(step["file"]) or ""
            plan = {"root_cause": data.get("root_cause", ""), "steps": steps}
            sp.set(steps=len(steps))
            self.r.emit("plan", plan=plan)
            return {"stage": "code", "plan": plan, "tokens": self.r._charge(state, prompt)}

    # ---------------- 编码专家：按语言分派子 agent ----------------
    def _language_plan(self, state: RepoState) -> list[tuple[str, list[str], list[dict]]]:
        """把计划步骤与候选文件按语言分组，每种语言交给一个编码子 agent。

        分组顺序与候选文件顺序一致；没有语言信息的文件单独成组，
        保证无扩展名或未登记语言的仓库仍然走同一条编码链路。
        """
        groups = state.get("language_groups") or group_paths_by_language(
            c.get("file", "") for c in state.get("candidates") or [])
        steps = (state.get("plan") or {}).get("steps") or []
        plan: list[tuple[str, list[str], list[dict]]] = []
        for lang, files in groups.items():
            lang_steps = [
                step for step in steps
                if isinstance(step, dict)
                and (step.get("lang") == lang
                     or language_for_path(str(step.get("file", ""))) == lang)
            ]
            plan.append((lang, files, lang_steps or steps))
        if not plan:
            files = [str(c.get("file", "")) for c in state.get("candidates") or [] if c.get("file")]
            plan.append(("", files[:3], steps))
        return plan

    def _step_coder(self, ctx, state: RepoState, lang: str, step: dict,
                    plan_steps: list[dict], step_idx: int, focus: str, streak: int,
                    start_steps: int, start_tokens: int,
                    carry_obs: list[str] | None = None) -> dict:
        """一个步骤子 agent：独立上下文，只处理一个目标文件。

        语言子 agent 把每个计划步骤交给这里，避免同一轮把多个文件的改动
        压进一个上下文；上一步的结论以观察形式带进来，改动仍然分步收集。
        """
        tools = self._tools("coder")
        write_tools = [tools_reg.TOOLS[n] for n in sorted(WRITE_TOOLS)
                       if n in tools_reg.TOOLS]
        tools_desc = "\n".join(f"- {t.name}({', '.join(t.params)}): {t.description}"
                               for t in [*tools, *write_tools])
        allowed = {t.name for t in tools}
        system = prompts.system_prompt(ROLE_SYSTEM["coder"], lang)
        new_obs: list[str] = list(carry_obs or [])
        if step.get("intent"):
            new_obs.insert(0, f"本步骤意图: {step['intent']}")
        calls: list[dict] = []
        pending: dict = {}
        tokens, steps = start_tokens, start_steps

        for iteration in range(self.max_coder_iters):
            snapshot = dict(state, steps=state.get("steps", 0) + steps, tokens=tokens)
            if self.r._budget_exceeded(snapshot):
                new_obs.append("(预算耗尽，交给评审)")
                break
            observations = state.get("scratchpad", [])[-4:] + new_obs[-4:]
            prompt = prompts.act_prompt(
                state["issue"], state.get("plan", {}), tools_desc, observations,
                state.get("notes", []),
                step_idx=step_idx + iteration,
                step_count=max(len(plan_steps), 1),
                no_patch_streak=streak if iteration == 0 else streak + 1,
                focus_file=focus,
                language=lang,
            )
            data = self.r.llm.json(prompt, system)
            steps += 1
            tokens = self.r._charge(snapshot, prompt)

            if data.get("patch"):
                pending = {"kind": "patch", "patch": str(data["patch"])}
                new_obs.append(f"({language_label(lang)} 已提出补丁，等待 apply 节点落盘)")
                calls.append({"tool": "apply_patch", "proposed": True, "language": lang})
                self.r.emit("proposed", kind="patch", language=lang,
                            preview=pending["patch"][:500])
                break
            if data.get("tool"):
                name = str(data["tool"])
                args = {k: v for k, v in (data.get("args") or {}).items() if k != "?"}
                if name in WRITE_TOOLS:
                    pending = {"kind": "tool", "tool": name, "args": args}
                    new_obs.append(f"({language_label(lang)} 已提出写操作 {name}，等待 apply 节点执行)")
                    calls.append({"tool": name, "proposed": True, "language": lang})
                    self.r.emit("proposed", kind="tool", tool=name, args=args, language=lang)
                    break
                if name in allowed and name in tools_reg.TOOLS:
                    out = tools_reg.TOOLS[name](ctx, **args)
                    new_obs.append(f"{name} -> {_clip_observation(out)}")
                    calls.append({"tool": name, "ok": not out.startswith(TOOL_ERROR),
                                  "language": lang})
                    self.r.emit("tool", name=name, args=args, preview=out[:200],
                                language=lang)
                    continue
                out = f"{TOOL_ERROR} 编码阶段不可用工具 {name}"
                new_obs.append(out)
                calls.append({"tool": name, "ok": False, "language": lang})
                break
            new_obs.append(f"({language_label(lang)} 编码专家未给出动作)")
            break

        return {"pending": pending, "observations": new_obs, "calls": calls,
                "steps": steps, "tokens": tokens}

    def _language_coder(self, ctx, state: RepoState, lang: str, plan_steps: list[dict],
                        focus: str, start_steps: int, start_tokens: int) -> dict:
        """语言子 agent：把该语言的每个计划步骤委派给独立的步骤子 agent。

        步骤按计划顺序执行；每一步只看到共享黑板与上一步的结论，改动逐条收集，
        最终交给 apply 节点按顺序落盘。计划步骤为空时退化为单个聚焦文件。
        """
        steps_plan = [step for step in plan_steps if isinstance(step, dict)]
        if not steps_plan:
            steps_plan = [{"file": focus, "intent": "定位可疑逻辑", "lang": lang}]
        base_idx = state.get("step_idx", 0)
        streak = state.get("no_patch_streak", 0)
        tokens, used_steps = start_tokens, start_steps
        observations: list[str] = []
        calls: list[dict] = []
        actions: list[dict] = []
        carry: list[str] = []

        for idx, step in enumerate(steps_plan):
            snapshot = dict(state, steps=state.get("steps", 0) + used_steps, tokens=tokens)
            if self.r._budget_exceeded(snapshot):
                observations.append("(预算耗尽，交给评审)")
                break
            step_focus = str(step.get("file") or focus)
            self.r.emit("handoff", role="step_coder", language=lang,
                        language_label=language_label(lang), file=step_focus,
                        step=idx + 1, step_count=len(steps_plan))
            result = self._step_coder(ctx, state, lang, step, steps_plan,
                                      base_idx + idx, step_focus, streak,
                                      used_steps, tokens, carry_obs=carry[-2:])
            observations.extend(result["observations"])
            calls.extend(result["calls"])
            used_steps, tokens = result["steps"], result["tokens"]
            if result["pending"]:
                actions.append(result["pending"])
                streak = 0
            else:
                streak += 1
            carry = result["observations"][-2:] or [
                f"(步骤 {idx + 1} 没有提出写操作)"]

        return {"pending": actions[0] if actions else {}, "actions": actions,
                "observations": observations, "calls": calls,
                "steps": used_steps, "tokens": tokens}

    def coder(self, state: RepoState) -> dict:
        with self.r._span("team.coder") as sp:
            self.r.emit("stage", stage="code")
            ctx = self.r.tool_ctx(state)
            plan = self._language_plan(state)
            all_obs: list[str] = []
            all_calls: list[dict] = []
            actions: list[dict] = []
            tokens = state.get("tokens", 0)
            steps = 0
            streak = state.get("no_patch_streak", 0)

            for lang, files, plan_steps in plan:
                focus = files[0] if files else self.r._focus_file(state, state.get("step_idx", 0))
                for step in plan_steps:
                    if isinstance(step, dict) and step.get("file"):
                        focus = str(step["file"])
                        break
                self.r.emit("handoff", role="coder", language=lang,
                            language_label=language_label(lang), files=files[:4])
                result = self._language_coder(ctx, state, lang, plan_steps, focus,
                                              steps, tokens)
                all_obs.extend(result["observations"])
                all_calls.extend(result["calls"])
                steps = result["steps"]
                tokens = result["tokens"]
                for pending in result["actions"]:
                    actions.append({**pending, "lang": lang})

            pending_id = ""
            if actions:
                pending_id = hashlib.sha1(
                    json.dumps(actions, sort_keys=True, ensure_ascii=False).encode("utf-8")
                ).hexdigest()[:16]
            new_streak = 0 if actions else streak + 1
            give_up = "" if actions else (
                f"编码专家连续 {new_streak} 轮没有提出写操作")
            sp.set(steps=steps, actions=len(actions), languages=len(plan), streak=new_streak)
            first = actions[0] if actions else {}
            return {
                "stage": "apply" if actions else "done",
                "scratchpad": all_obs,
                "tool_calls": all_calls,
                "steps": state.get("steps", 0) + steps,
                "tokens": tokens,
                "pending_action": first,
                "pending_actions": actions,
                "pending_action_id": pending_id,
                "pending_patch": first.get("patch", "") if first else "",
                "pending_files": _patch_files(first.get("patch", "")) if first else [],
                "apply_error": "",
                "no_patch_streak": new_streak,
                "give_up": give_up,
            }

    # ---------------- 落盘（唯一写节点，审批闸在这里） ----------------
    def apply(self, state: RepoState) -> dict:
        return self.r.apply(state)

    # ---------------- 评审专家（验证 + Reflexion） ----------------
    def reviewer(self, state: RepoState) -> dict:
        with self.r._span("team.review") as sp:
            self.r.emit("stage", stage="review")
            ctx = self.r.tool_ctx(state)
            result = execute_test(ctx, state.get("test_cmd") or None,
                                  plan=state.get("test_plan") or None)
            if result.kind == "unavailable" and not result.runner:
                result = execute_lint(ctx)
            ok, reason = judge(result)
            kind = getattr(result, "kind", "unknown")
            log_text = result.summary(6000)
            if reason:
                log_text = f"{reason}\n{log_text}"
            sandbox = getattr(self.r, "sandbox", None)
            diff = getattr(sandbox, "diff", lambda: "")() or ""
            changed_tests = diff_test_paths(diff)
            if ok and changed_tests:
                ok = False
                reason = "补丁包含测试基线文件改动: " + ", ".join(changed_tests[:3])
                log_text = f"{reason}\n{log_text}"
            self.r.emit("verify", ok=ok, kind=kind, log=log_text[:800])
            if ok:
                sp.set(ok=True)
                return {"stage": "done", "last_test_ok": True,
                        "test_runs": [{"log": log_text[:8000], "ok": True, "kind": kind}]}
            actions = [f"{c.get('tool')} ok={c.get('ok')} proposed={c.get('proposed')}"
                       for c in state.get("tool_calls", [])[-8:]]
            prompt = prompts.reflect_prompt(
                state["issue"], log_text, state.get("plan", {}),
                actions=actions, observations=state.get("scratchpad", [])[-6:],
                prev_notes=state.get("notes", [])[-4:],
                apply_error=state.get("apply_error", ""),
                languages=state.get("languages") or [],
            )
            data = self.r.llm.json(prompt, ROLE_SYSTEM["reviewer"])
            notes: list[str] = []
            if data.get("diagnosis"):
                notes.append(f"诊断: {data['diagnosis']}")
            if data.get("next_check"):
                notes.append(f"下一步: {data['next_check']}")
            if data.get("patch_hint"):
                notes.append(f"补丁方向: {data['patch_hint']}")
            if not notes:
                lines = [ln.strip()[:160] for ln in log_text.splitlines()
                         if any(k in ln for k in ("Error", "assert", "FAILED", "E   "))][:3]
                notes = ["(脚本化复盘) 失败信号: " + (lines[0] if lines else "无明确失败行")]
            retries = state.get("retries", 0) + 1
            sp.set(ok=False, retries=retries)
            run_info = {"log": log_text[:8000], "ok": False, "kind": kind}
            if reason:
                run_info["reason"] = reason
            return {"stage": "code" if retries < 2 else "done", "last_test_ok": False,
                    "notes": notes, "retries": retries,
                    "test_runs": [run_info],
                    "tokens": self.r._charge(state, prompt + log_text)}

    # ---------------- 收尾（复用单 agent） ----------------
    def finalize(self, state: RepoState) -> dict:
        return self.r.finalize(state)

    # ---------------- 装配 ----------------
    def build(self, checkpointer=None, interrupt_before: list[str] | None = None):
        from langgraph.graph import END, START, StateGraph

        g = StateGraph(RepoState)
        for name in ("supervisor", "locator", "planner", "coder", "apply", "reviewer", "finalize"):
            g.add_node(name, getattr(self, name))

        g.add_edge(START, "supervisor")
        g.add_conditional_edges(
            "supervisor", lambda s: s.get("next", "finalize"),
            {k: k for k in ("locator", "planner", "coder", "apply", "reviewer", "finalize")})
        for n in _ROLE_NODES + ("apply",):
            g.add_edge(n, "supervisor")
        g.add_edge("finalize", END)

        kwargs: dict[str, Any] = {}
        if checkpointer is not None:
            kwargs["checkpointer"] = checkpointer
        if interrupt_before:
            kwargs["interrupt_before"] = interrupt_before
        return g.compile(**kwargs)
