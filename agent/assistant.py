"""顶层 assistant 图：路由 + 三层记忆（checkpointer 会话/工作 + store 长期）+ 通用 TODO。"""

import json
import re
from typing import Annotated, TypedDict

from langchain_core.messages import (AIMessage, HumanMessage, RemoveMessage,
                                     SystemMessage)
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.store.base import BaseStore

from agent.router import route_task
from agent.workflows import select_workflow


class AssistantState(TypedDict):
    messages: Annotated[list, add_messages]   # 会话记忆
    route: str
    todo: list                                # 工作记忆：[{"id","text","status","source"}]
    recalled: str                             # 本轮长期记忆（临时）
    workspace: str


def _last_human(messages) -> str:
    for m in reversed(messages):
        if isinstance(m, HumanMessage):
            return str(m.content)
    return ""


def _recent_text(messages, k=6) -> str:
    lines = []
    for m in messages[-k:]:
        if isinstance(m, HumanMessage):
            lines.append(f"用户: {str(m.content)[:300]}")
        elif isinstance(m, AIMessage) and m.content:
            lines.append(f"助手: {str(m.content)[:300]}")
    return "\n".join(lines)


def _est_tokens(messages) -> int:
    return sum(len(str(getattr(m, "content", ""))) for m in messages) // 3


def _fmt_todo(todo) -> str:
    if not todo:
        return "(空)"
    mark = {"done": "[x]", "pending": "[ ]"}
    return "\n".join(f"  {mark.get(t.get('status'),'[ ]')} {t.get('text','')}" for t in todo)


def _extract_json(text):
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except Exception:
        try:
            return json.loads(re.sub(r'"\s*\n\s*"', "", m.group(0)))
        except Exception:
            return None


def build_context(state, user) -> str:
    """给 plan/workflow 拼任务简报（放进 user message）。"""
    parts = []
    if state.get("recalled"):
        parts.append(f"【长期记忆】{state['recalled']}")
    recent = _recent_text(state["messages"][:-1])
    if recent:
        parts.append(f"【近期对话】\n{recent}")
    if state.get("todo"):
        parts.append(f"【当前TODO】\n{_fmt_todo(state['todo'])}")
    parts.append(f"【当前任务】{user}")
    return "\n".join(parts)


def build_assistant(*, llms, exec_solo, exec_plan, exec_workflow,
                    checkpointer, store, recent_k=6, compact_threshold=8000,
                    on_route=None, route_override=None, forced_workflow=None):
    """exec_solo(messages,recalled)->list[msg]; exec_plan(brief)->summary;
       exec_workflow(wf_name,brief)->summary。"""
    import asyncio

    def _ns(state):
        import hashlib
        pid = hashlib.md5(state.get("workspace", "default").encode()).hexdigest()[:8]
        return ("memory", pid)

    async def compact(state: AssistantState):
        msgs = state["messages"]
        if _est_tokens(msgs) < compact_threshold or len(msgs) <= recent_k + 2:
            return {}
        old, _ = msgs[:-recent_k], msgs[-recent_k:]
        prompt = ("把下面的开发对话压缩成结构化摘要，保留：目标、已完成的关键产出与决策、"
                  "当前文件/模块结构、待办；丢弃啰嗦的过程细节。\n\n"
                  + _recent_text(old, k=len(old)))
        summary = (await llms["router"].ainvoke(prompt)).content
        removals = [RemoveMessage(id=m.id) for m in old if getattr(m, "id", None)]
        return {"messages": removals + [SystemMessage(content=f"[历史摘要]\n{summary}")]}

    async def recall(state: AssistantState, *, store: BaseStore):
        try:
            items = await store.asearch(_ns(state), limit=20)
            text = "；".join(i.value.get("text", "") for i in items) if items else ""
        except Exception:
            text = ""
        return {"recalled": text}

    async def route(state: AssistantState):
        if route_override:
            if on_route:
                on_route(route_override, "(手动指定)")
            return {"route": route_override}
        user = _last_human(state["messages"])
        ctx = _recent_text(state["messages"][:-1], recent_k)
        task = f"{ctx}\n当前: {user}" if ctx else user
        r, reason = await asyncio.to_thread(route_task, llms["router"], task)
        if on_route:
            on_route(r, reason)
        return {"route": r}

    def route_edge(state):
        return state.get("route", "solo")

    async def solo_node(state: AssistantState):
        new = await exec_solo(state["messages"], state.get("recalled", ""))
        return {"messages": new}

    async def plan_node(state: AssistantState):
        user = _last_human(state["messages"])
        summary = await exec_plan(build_context(state, user))
        return {"messages": [AIMessage(content=summary)]}

    async def workflow_node(state: AssistantState):
        user = _last_human(state["messages"])
        if forced_workflow:
            wf_name = forced_workflow
        else:
            wf_name, _ = await asyncio.to_thread(select_workflow, llms["selector"], user)
        summary = await exec_workflow(wf_name, build_context(state, user))
        return {"messages": [AIMessage(content=summary)]}

    async def reflect(state: AssistantState, *, store: BaseStore):
        """一次 LLM：更新 TODO + 提取长期记忆。所有模式的成果都经这里反映到 TODO。"""
        user = _last_human(state["messages"])
        outcome = next((m.content for m in reversed(state["messages"])
                        if isinstance(m, AIMessage) and m.content), "")
        cur = json.dumps(state.get("todo", []), ensure_ascii=False)
        prompt = (
            "你在维护一个开发任务的 TODO 和长期记忆。只能根据【本轮明确发生的事】更新。\n\n"
            f"当前 TODO(JSON): {cur}\n"
            f"本轮用户要求: {user}\n本轮实际完成: {outcome}\n\n"
            "严格规则：\n"
            "1. 【禁止编造】不得凭空生成任务、文件名、路径；不得添加与本轮无关的项。\n"
            "2. 查看/诊断/提问/解释这类没有实际代码产出的轮次，【不要】新增 TODO。\n"
            "3. 只有当本轮明确【完成】了某事，才把对应项标 done；只有用户【明确要做】"
            "且尚未完成的具体开发任务，才加 pending。\n"
            "4. 已有 TODO 中与本轮无关的项保持原样，不要删改。\n"
            "5. 没有任何实质变化时，原样返回当前 TODO、memories 为空。\n\n"
            '输出 JSON：{"todo": [完整TODO数组，每项{"id":int,"text":str,'
            '"status":"pending"或"done","source":str}], '
            '"memories": [本轮明确体现的长期事实(用户偏好/技术栈/约定)，最多3条，宁缺毋滥，没有就空]}\n'
            "只输出 JSON。"
        )
        out = {}
        try:
            llm = llms.get("planner") or llms["router"]
            data = _extract_json((await llm.ainvoke(prompt)).content) or {}
            todo = data.get("todo")
            if isinstance(todo, list):
                out["todo"] = todo
            import uuid
            for mem in data.get("memories", []) or []:
                if isinstance(mem, str) and mem.strip():
                    await store.aput(_ns(state), str(uuid.uuid4()), {"text": mem.strip()})
        except Exception:
            pass
        return out

    g = StateGraph(AssistantState)
    for name, fn in [("compact", compact), ("recall", recall), ("route", route),
                     ("solo", solo_node), ("plan", plan_node),
                     ("workflow", workflow_node), ("reflect", reflect)]:
        g.add_node(name, fn)
    g.add_edge(START, "compact")
    g.add_edge("compact", "recall")
    g.add_edge("recall", "route")
    g.add_conditional_edges("route", route_edge,
                            {"solo": "solo", "plan": "plan", "workflow": "workflow"})
    for n in ("solo", "plan", "workflow"):
        g.add_edge(n, "reflect")
    g.add_edge("reflect", END)
    return g.compile(checkpointer=checkpointer, store=store)
