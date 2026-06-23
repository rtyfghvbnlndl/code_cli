"""异步多 agent 引擎：coder / reviewer / 动态主管 / 并行规划团队（让 team/plan 也能用 MCP 工具）。"""

import asyncio
import time

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool

from agent.mcp_agent import build_async_agent
from agent.planned_team import build_coder_task, compute_batches, make_plan, parse_status
from agent.specialists import CODER_PROMPT, MASTER_PROMPT, REVIEWER_PROMPT

# Reviewer 只读子集（无 write/edit）
READONLY_NAMES = {"read_text_file", "read_file", "list_directory",
                  "directory_tree", "search_files", "get_file_info"}


def split_tools(tools):
    """把工具分成 (coder用全部, reviewer用只读子集)。"""
    reviewer = [t for t in tools if t.name in READONLY_NAMES]
    return tools, reviewer


async def _run_sub(llm, tools, prompt, task_text, max_steps=20, logger=None, on_msg=None, name="agent"):
    """跑一个异步 sub-agent，返回它最后的文字报告。

    on_msg(msg): 可选回调，传了就【流式】把 sub-agent 内部每条新消息回调出去
    （让原本隐藏的 sub-agent 调用可见）；不传则一次性 ainvoke。
    name: 追踪里给这个 sub-agent 的 generation 命名。
    """
    app = build_async_agent(llm, tools, prompt, max_steps=max_steps, logger=logger, agent_name=name)
    state = {"messages": [HumanMessage(content=task_text)], "workspace": "", "step_count": 0}
    if on_msg is None:
        final = await app.ainvoke(state, {"recursion_limit": 60})
    else:
        final, seen = None, 1                       # 跳过 index 0 的任务消息
        async for ev in app.astream(state, {"recursion_limit": 60}, stream_mode="values"):
            final = ev
            for m in ev["messages"][seen:]:
                on_msg(m)
            seen = len(ev["messages"])
    for m in reversed(final["messages"]):
        if isinstance(m, AIMessage) and m.content:
            return m.content
    return "(无报告)"


async def run_coder_async(llm, coder_tools, task_text, logger=None, on_msg=None):
    return await _run_sub(llm, coder_tools, CODER_PROMPT, task_text, logger=logger, on_msg=on_msg, name="coder")


async def run_reviewer_async(llm, reviewer_tools, task_text, logger=None, on_msg=None):
    report = await _run_sub(llm, reviewer_tools, REVIEWER_PROMPT, task_text, logger=logger, on_msg=on_msg, name="reviewer")
    up = report.upper()
    approved = "APPROVED" in up and "NEEDS_REVISION" not in up
    return report, approved


# ============================================================
# 异步动态主管（Master+Sub）
# ============================================================
def make_dispatch_tools_async(llm, coder_tools, reviewer_tools, logger=None):
    @tool(parse_docstring=True)
    async def dispatch_coder(task: str) -> str:
        """派一名资深程序员去实现或修改代码（能读写/编辑文件、跑命令、看网页）。

        Args:
            task: 给程序员的具体开发任务，越详细越好。他看不到对话历史，全靠这段描述。
        """
        return await run_coder_async(llm, coder_tools, task, logger=logger)

    @tool(parse_docstring=True)
    async def dispatch_reviewer(task: str) -> str:
        """派一名独立审查员去审查代码（只读，不会改）。返回意见，末尾含 VERDICT。

        Args:
            task: 要审查的需求/范围说明。
        """
        report, _ = await run_reviewer_async(llm, reviewer_tools, task, logger=logger)
        return report

    return [dispatch_coder, dispatch_reviewer]


def build_master_async(llm, coder_tools, reviewer_tools, logger=None, max_steps=15):
    dt = make_dispatch_tools_async(llm, coder_tools, reviewer_tools, logger=logger)
    return build_async_agent(llm, dt, MASTER_PROMPT, max_steps=max_steps, logger=logger)


# ============================================================
# 异步并行规划团队（S1-S4 的异步版：gather 取代线程池）
# ============================================================
async def run_planned_team_async(llms, coder_tools, task, on_event=None, logger=None,
                                 max_concurrency=4, max_retries=1):
    """llms: 角色->llm 字典，规划用 llms['planner']、写代码用 llms['coder']。"""
    emit = on_event or (lambda *a, **k: None)
    llm_planner, llm_coder = llms["planner"], llms["coder"]

    # 规划/重规划是 sync 的 llm.invoke，放线程里跑避免卡事件循环
    from agent.planned_team import _replan
    modules = await asyncio.to_thread(make_plan, llm_planner, task)
    batches = compute_batches(modules)
    emit("plan", (modules, batches))

    by_id = {m["id"]: m for m in modules}
    results: dict[str, tuple[str, str]] = {}

    def deps_of(m):
        return [by_id[d] for d in m.get("depends_on", []) if d in by_id]

    for bi, batch in enumerate(batches, 1):
        runnable, skipped = [], []
        for m in batch:
            bad = [d for d in m.get("depends_on", []) if d in by_id and results.get(d, ("", ""))[0] != "DONE"]
            (skipped if bad else runnable).append((m, bad))

        emit("batch_start", (bi, batch, len(runnable), max_concurrency))
        for m, bad in skipped:
            results[m["id"]] = ("SKIPPED", f"依赖未完成: {bad}")
            emit("module_done", (m, "SKIPPED", f"依赖未完成: {bad}", False, 0.0))

        # ---- 并发执行（Semaphore 限并发度）----
        sem = asyncio.Semaphore(max_concurrency)

        async def do(m):
            async with sem:
                t = time.time()
                on_msg = lambda msg, mid=m["id"]: emit("submsg", (mid, msg))
                report = await run_coder_async(llm_coder, coder_tools,
                                               build_coder_task(m, deps_of(m)), logger=logger, on_msg=on_msg)
                status, detail = parse_status(report)
                return m, status, detail, report, time.time() - t

        t0 = time.time()
        done = await asyncio.gather(*[do(m) for m, _ in runnable])
        for m, status, detail, report, elapsed in done:
            results[m["id"]] = (status, report)
            emit("module_done", (m, status, detail, False, elapsed))
        emit("batch_end", (bi, len(runnable), time.time() - t0))

        # ---- 收齐后 replan 失败模块（解读A）----
        for m, _ in runnable:
            for _attempt in range(max_retries):
                status = results[m["id"]][0]
                if status in ("DONE", "SKIPPED"):
                    break
                detail = parse_status(results[m["id"]][1])[1]
                emit("replan", (m, status, detail))
                guide = await asyncio.to_thread(_replan, llm_planner, m, status, detail, task)
                t = time.time()
                on_msg = lambda msg, mid=m["id"]: emit("submsg", (mid, msg))
                report = await run_coder_async(
                    llm_coder, coder_tools,
                    build_coder_task(m, deps_of(m), extra=f"【上次失败，主管指引】{guide}"),
                    logger=logger, on_msg=on_msg)
                status2, detail2 = parse_status(report)
                results[m["id"]] = (status2, report)
                emit("module_done", (m, status2, detail2, True, time.time() - t))

    emit("summary", results)
    return modules, batches, results
