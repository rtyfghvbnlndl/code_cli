"""统一入口（异步）：路由 + MCP + 三层记忆 + 持续对话。

用法：
    python auto_cli.py                 # 进入对话
    python auto_cli.py "需求..."        # 先跑这句再继续对话
    python auto_cli.py "需求" --route plan
"""

import argparse
import asyncio
import io
import sys
import time
import uuid
from pathlib import Path

sys.stdin = io.TextIOWrapper(sys.stdin.buffer, encoding="utf-8")
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", line_buffering=True)

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.store.memory import InMemoryStore
from rich.console import Console
from rich.panel import Panel

from agent.assistant import build_assistant
from agent.async_team import run_planned_team_async
from agent.logger import InteractionLogger
from agent.mcp_agent import build_async_agent
from agent.sandbox import Sandbox, make_sandbox_tool
from agent.tools import make_tools
from agent.workflows import WORKFLOWS
import tracing
from config import ROLE_MODELS, get_llm

console = Console()

STATUS_COLOR = {"DONE": "green", "BLOCKED": "yellow", "FAILED": "red", "SKIPPED": "dim"}

SOLO_PROMPT = """你是一个代码助手，能读写/编辑/搜索文件、运行命令、读取网页。
工具：fetch(看网页) / read_text_file / write_file / edit_file / directory_tree /
search_files / run_command。
先了解现状再动手，写完尽量运行验证。路径用相对工作目录。运行 Python 用 `python`（Windows）。
完成后用一两句话总结，不要再调用工具。"""


def _short(o, n=160):
    s = str(o).replace("\n", " ")
    return s if len(s) <= n else s[:n] + "..."


def _tool_text(content):
    """把 MCP 工具返回的 [{'type':'text','text':...}] 解包成纯文本；原生工具是字符串直接返回。"""
    if isinstance(content, list):
        parts = [b.get("text", "") for b in content if isinstance(b, dict)]
        joined = " ".join(p for p in parts if p)
        return joined or str(content)
    return str(content)


def render_msg(msg, who):
    if isinstance(msg, AIMessage):
        if msg.content:
            console.print(f"\n[bold green]{who}[/] {msg.content}")
        for tc in msg.tool_calls or []:
            arg = (tc["args"].get("task") or tc["args"].get("command")
                   or tc["args"].get("url") or tc["args"].get("path") or _short(tc["args"], 80))
            console.print(f"  [cyan]调用[/] [bold]{tc['name']}[/]  [dim]{_short(arg, 100)}[/]")
    elif isinstance(msg, ToolMessage):
        console.print(f"       [dim]结果  {_short(_tool_text(msg.content), 200)}[/]")


def render_sub(label, msg):
    """渲染 sub-agent（plan 的程序员 / workflow 的 coder/reviewer）的内部调用，带标签缩进。"""
    if isinstance(msg, AIMessage):
        if msg.content:
            console.print(f"      [dim]{label} | {_short(msg.content, 140)}[/]")
        for tc in msg.tool_calls or []:
            arg = (tc["args"].get("command") or tc["args"].get("url")
                   or tc["args"].get("path") or _short(tc["args"], 70))
            console.print(f"      [dim]{label} | 调用 {tc['name']}  {_short(arg, 80)}[/]")
    elif isinstance(msg, ToolMessage):
        console.print(f"        [dim]{label} | 结果 {_short(_tool_text(msg.content), 140)}[/]")


def make_plan_on_event():
    def on_event(stage, payload):
        if stage == "plan":
            modules, batches = payload
            console.print("[bold]规划[/] 拆解为模块：")
            for m in modules:
                console.print(f"    {m['id']}  文件 {m['file']}  依赖 {','.join(m['depends_on']) or '无'}")
            console.print("[bold]执行批次[/]（同批次可并行）：")
            for i, b in enumerate(batches, 1):
                tag = "  [可并行]" if len(b) > 1 else ""
                console.print(f"    批次{i}: {', '.join(x['id'] for x in b)}{tag}")
        elif stage == "batch_start":
            bi, batch, n_run, conc = payload
            how = f"并发 {min(n_run, conc)} 路" if n_run > 1 and conc > 1 else "单个"
            console.print(f"\n[bold blue]批次 {bi}[/] 派出程序员 {', '.join(m['id'] for m in batch)}  [dim]({how})[/]")
        elif stage == "batch_end":
            bi, n_run, elapsed = payload
            console.print(f"  [dim]批次 {bi} 完成，{n_run} 个模块，耗时 {elapsed:.1f}s[/]")
        elif stage == "submsg":
            label, msg = payload
            render_sub(label, msg)
        elif stage == "module_done":
            module, status, detail, is_retry, elapsed = payload
            color = STATUS_COLOR.get(status, "white")
            tag = "[bold]重试后[/] " if is_retry else ""
            console.print(f"    {tag}[{color}]{status}[/]  {module['id']}  [dim]{elapsed:.1f}s  {detail[:60]}[/]")
        elif stage == "replan":
            module, status, detail = payload
            console.print(f"    [yellow]重规划[/] {module['id']}  [dim]（上次 {status}）[/]")
    return on_event


def make_workflow_on_event():
    """workflow 固定流程的步骤渲染。"""
    def on_event(stage, payload):
        if stage == "step":
            name, desc = payload
            console.print(f"\n[bold blue]步骤 {name}[/]  [dim]{desc}[/]")
        elif stage == "submsg":
            label, msg = payload
            render_sub(label, msg)
        elif stage == "timing":
            name, elapsed = payload
            console.print(f"  [dim]步骤 {name} 耗时 {elapsed:.1f}s[/]")
        elif stage == "review":
            rnd, approved, review = payload
            color = "green" if approved else "red"
            verdict = "通过" if approved else "需返工"
            console.print(f"  [{color}]审查 第{rnd}轮结论 {verdict}[/]  [dim]{_short(review, 120)}[/]")
        elif stage == "done":
            approved = payload
            console.print(f"[bold]流程结束 — {'通过' if approved else '未完全通过'}[/]")
    return on_event


async def _stream(app, state, who):
    seen = len(state["messages"])
    last = None
    async for event in app.astream(state, {"recursion_limit": 60}, stream_mode="values"):
        last = event
        for m in event["messages"][seen:]:
            render_msg(m, who)
        seen = len(event["messages"])
    return last["messages"] if last else state["messages"]


async def main():
    parser = argparse.ArgumentParser(description="统一入口：路由+MCP+持续对话")
    parser.add_argument("task", nargs="?")
    parser.add_argument("--workspace", default=".",
                        help="沙箱根目录，默认当前目录；分析已有项目就指到项目路径")
    parser.add_argument("--route", choices=["auto", "solo", "workflow", "plan"], default="auto")
    parser.add_argument("--workflow", choices=list(WORKFLOWS), default=None,
                        help="workflow 路由时强制用某条流程（默认自动选）")
    parser.add_argument("--workers", type=int, default=4, help="plan 并发度")
    parser.add_argument("--no-log", action="store_true")
    args = parser.parse_args()

    workspace = str(Path(args.workspace).resolve())
    Path(workspace).mkdir(parents=True, exist_ok=True)
    logger = None if args.no_log else InteractionLogger(log_dir="logs")

    console.print(Panel(
        f"[bold]统一代码 agent[/]  (路由 + MCP + 持续对话)\n"
        f"模式: solo 单agent / workflow 固定流程 / plan 并行团队（均接 MCP）\n"
        f"工作目录: [cyan]{workspace}[/]\n"
        f"命令: [bold]/cd <dir>[/] 切换沙箱  [bold]/allow <path>[/] 扩展沙箱  "
        f"[bold]/sandbox[/] 查看  [bold]exit[/] 退出。",
        border_style="green"))

    sandbox = Sandbox(workspace)
    llms = {r: get_llm(role=r) for r in
            ("router", "selector", "planner", "coder", "reviewer", "solo")}
    console.print("[dim]分角色模型  " + " | ".join(
        f"{r}:{ROLE_MODELS[r]}" for r in ("router", "planner", "coder", "reviewer")) + "[/]")
    session_id = uuid.uuid4().hex[:12]
    if tracing.enabled():
        console.print(f"[dim]Langfuse 追踪已启用，会话 {session_id}[/]")

    # 随沙箱变更被重建的工具集；executor 在调用时读它们的最新值，故 assistant 图只建一次
    coder_tools = reviewer_tools = solo_tools = None

    async def build_from_sandbox():
        """按当前 sandbox.allowed 连 MCP、配各角色工具。沙箱变更后重调（只换工具，不重建图）。"""
        nonlocal coder_tools, reviewer_tools, solo_tools
        client = MultiServerMCPClient({
            "fetch": {"command": sys.executable, "args": ["-m", "mcp_server_fetch"], "transport": "stdio"},
            "filesystem": {"command": "npx",
                           "args": ["-y", "@modelcontextprotocol/server-filesystem", *sandbox.allowed],
                           "cwd": sandbox.primary, "transport": "stdio"},
        })
        mcp = {t.name: t for t in await client.get_tools()}
        run = make_tools(sandbox.primary, only=["run_command"])
        pick = lambda names: [mcp[n] for n in names if n in mcp]
        web = pick(["fetch"])
        files_w = pick(["read_text_file", "write_file", "edit_file",
                        "create_directory", "directory_tree", "search_files"])
        files_r = pick(["read_text_file", "directory_tree", "search_files"])
        sb_tool = make_sandbox_tool(sandbox, console)
        solo_tools = files_w + run + web + [sb_tool]   # 沙箱申请工具只给 solo
        coder_tools = files_w + run
        reviewer_tools = files_r + run
        sandbox.dirty = False

    console.print("[dim]连接 MCP server (fetch + filesystem) ...[/]")
    await build_from_sandbox()
    console.print(f"[dim]{sandbox.describe()}[/]")
    if not any(Path(sandbox.primary).iterdir()):
        console.print("[yellow]提示: 当前沙箱目录为空。若要分析已有项目，"
                      "请用 --workspace <项目路径> 启动，或在对话里 /cd <项目路径>。[/]")

    # ---- 三种模式的执行器（闭包读 live tools，沙箱变更不用重建图）----
    async def exec_solo(messages, recalled):
        # 合并系统提示：SOLO_PROMPT + 长期记忆 + 历史里已有的 System(如压缩摘要)
        sys_text = SOLO_PROMPT
        if recalled:
            sys_text += f"\n\n【长期记忆】{recalled}"
        extras = [str(m.content) for m in messages if isinstance(m, SystemMessage)]
        if extras:
            sys_text += "\n\n" + "\n".join(extras)
        convo = [m for m in messages if not isinstance(m, SystemMessage)]
        run_input = [SystemMessage(content=sys_text)] + convo
        app = build_async_agent(llms["solo"], solo_tools, SOLO_PROMPT, max_steps=25,
                                logger=logger, agent_name="solo")
        console.print("[dim]执行: 单 agent 直接处理[/]")
        seen, final = len(run_input), None
        async for ev in app.astream({"messages": run_input, "workspace": sandbox.primary,
                                     "step_count": 0}, {"recursion_limit": 60}, stream_mode="values"):
            final = ev
            for m in ev["messages"][seen:]:
                render_msg(m, "助手")
            seen = len(ev["messages"])
        return final["messages"][len(run_input):] if final else []   # 只返回 solo 新产生的消息(全量)

    async def exec_plan(brief):
        console.print("[dim]执行: 规划并行团队（拆模块 -> 契约 -> 并发实现）[/]")
        _, _, results = await run_planned_team_async(
            llms, coder_tools, brief, on_event=make_plan_on_event(),
            logger=logger, max_concurrency=args.workers)
        done = sum(1 for s, _ in results.values() if s == "DONE")
        mods = "，".join(f"{mid}={st}" for mid, (st, _) in results.items())
        return f"用 plan 完成 {done}/{len(results)} 个模块：{mods}"

    async def exec_workflow(wf_name, brief):
        desc, wf_fn = WORKFLOWS[wf_name]
        console.print(f"[dim]执行: workflow({wf_name}) {desc}[/]")
        approved = await wf_fn(llms, coder_tools, reviewer_tools, brief,
                               on_event=make_workflow_on_event(), logger=logger)
        return f"用 workflow({wf_name}) 完成，{'通过' if approved else '未完全通过'}"

    def on_route(r, reason):
        console.print(f"\n[bold]路由判断[/]  ->  [bold cyan]{r.upper()}[/]  [dim]{_short(reason, 120)}[/]")

    # ---- 三层记忆：checkpointer(会话+工作) + store(长期)，整个会话建一次 ----
    ckpt, store = InMemorySaver(), InMemoryStore()
    assistant = build_assistant(
        llms=llms, exec_solo=exec_solo, exec_plan=exec_plan, exec_workflow=exec_workflow,
        checkpointer=ckpt, store=store, on_route=on_route,
        route_override=(None if args.route == "auto" else args.route),
        forced_workflow=args.workflow)
    cfg = {"configurable": {"thread_id": session_id}}

    async def handle_command(cmd) -> bool:
        if cmd == "/sandbox":
            console.print(f"[bold]当前沙箱[/]  {sandbox.describe()}")
            return True
        for prefix, mode in (("/cd ", "switch"), ("/allow ", "add")):
            if cmd.startswith(prefix):
                p = str(Path(cmd[len(prefix):].strip()).resolve())
                console.print(f"[bold yellow]沙箱变更[/]  {mode}  ->  [cyan]{p}[/]")
                ans = (await asyncio.to_thread(console.input, "  确认? [y/N] ")).strip().lower()
                if ans in ("y", "yes"):
                    sandbox.request(mode, p)
                    console.print("[dim]重连 MCP 应用变更 ...[/]")
                    await build_from_sandbox()
                    console.print(f"[dim]{sandbox.describe()}[/]")
                else:
                    console.print("[dim]已取消。[/]")
                return True
        return False

    pending = args.task
    while True:
        if pending:
            user, pending = pending, None
        else:
            user = (await asyncio.to_thread(console.input, "\n[bold blue]你 >[/] ")).strip()
        if not user:
            continue
        if user.lower() in ("exit", "quit", "q"):
            break
        if user.startswith("/") and await handle_command(user):
            continue
        if sandbox.dirty:   # agent 上一轮申请的沙箱变更，下一轮生效
            console.print("[dim]应用上一轮批准的沙箱变更，重连 MCP ...[/]")
            await build_from_sandbox()
            console.print(f"[dim]{sandbox.describe()}[/]")

        t_turn = time.time()
        with tracing.turn(name="turn", session_id=session_id, user_input=user):
            await assistant.ainvoke(
                {"messages": [HumanMessage(content=user)], "workspace": sandbox.primary}, cfg)
        # 显示本轮后的工作记忆 TODO
        todo = assistant.get_state(cfg).values.get("todo", [])
        if todo:
            console.print("[bold]当前 TODO[/]")
            for t in todo:
                tag = "完成" if t.get("status") == "done" else "待办"
                console.print(f"  - ({tag}) {t.get('text','')}")
        console.print(f"[bold]本轮耗时 {time.time() - t_turn:.1f}s[/]")

    tracing.flush()
    console.print("\n[dim]再见。[/]")


if __name__ == "__main__":
    asyncio.run(main())
