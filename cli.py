"""【遗留】单 agent 交互入口：多轮对话 + 危险操作确认 + rich 美化。"""

import argparse
import io
import sys
from pathlib import Path

# 强制 UTF-8 读写，避免 Windows 控制台/管道的中文与 emoji 乱码、代理字符报错
sys.stdin = io.TextIOWrapper(sys.stdin.buffer, encoding="utf-8")
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", line_buffering=True)
sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", line_buffering=True)

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from rich.console import Console
from rich.panel import Panel
from rich.prompt import Confirm
from rich.syntax import Syntax

from agent import build_agent
from agent.logger import InteractionLogger
from config import get_llm

console = Console()


def make_confirm_fn():
    """返回一个护栏确认函数：危险操作执行前展示详情并问用户 y/n。"""

    def confirm(tool_name: str, args: dict) -> bool:
        if tool_name == "write_file":
            path = args.get("path", "?")
            content = args.get("content", "")
            lang = _guess_lang(path)
            console.print(Panel(
                Syntax(content, lang, theme="monokai", line_numbers=True, word_wrap=True),
                title=f"✍️  即将写入 [bold cyan]{path}[/]",
                border_style="yellow",
            ))
        elif tool_name == "run_command":
            cmd = args.get("command", "")
            console.print(Panel(
                f"[bold white]{cmd}[/]",
                title="⚡ 即将执行命令",
                border_style="red",
            ))
        return Confirm.ask("  [bold yellow]批准这个操作吗？[/]", default=True)

    return confirm


def _guess_lang(path: str) -> str:
    ext = Path(path).suffix.lower()
    return {
        ".py": "python", ".js": "javascript", ".ts": "typescript",
        ".html": "html", ".css": "css", ".json": "json",
        ".md": "markdown", ".sh": "bash", ".sql": "sql",
    }.get(ext, "text")


def run_turn(app, messages, workspace):
    """执行一轮 agent，流式打印过程，返回更新后的 messages。"""
    state = {"messages": messages, "workspace": workspace, "step_count": 0}
    last_event = None
    seen = len(messages)  # 只打印本轮新增的消息

    for event in app.stream(state, stream_mode="values"):
        last_event = event
        msgs = event["messages"]
        for msg in msgs[seen:]:
            _render(msg)
        seen = len(msgs)

    return last_event["messages"] if last_event else messages


def _render(msg):
    """把一条消息渲染到终端。"""
    if isinstance(msg, AIMessage):
        if msg.content:
            console.print(f"\n[bold green]🤖 助手[/] {msg.content}")
        for tc in msg.tool_calls or []:
            console.print(f"[dim]🔧 {tc['name']}({_short(tc['args'])})[/]")
    elif isinstance(msg, ToolMessage):
        console.print(f"[dim]   ↳ {_short(msg.content, 300)}[/]")


def _short(obj, n=140):
    s = str(obj).replace("\n", " ")
    return s if len(s) <= n else s[:n] + "..."


def main():
    parser = argparse.ArgumentParser(description="CLI 代码助手 agent")
    parser.add_argument("--workspace", default="workspace", help="工作目录（沙箱）")
    parser.add_argument("--max-steps", type=int, default=25, help="单轮最大步数")
    parser.add_argument("--no-log", action="store_true", help="关闭交互日志")
    args = parser.parse_args()

    workspace = str(Path(args.workspace).resolve())
    Path(workspace).mkdir(parents=True, exist_ok=True)

    logger = None if args.no_log else InteractionLogger(log_dir="logs")

    llm = get_llm()
    app = build_agent(
        llm, workspace,
        confirm_fn=make_confirm_fn(),
        max_steps=args.max_steps,
        logger=logger,
    )

    log_line = f"\n日志: [cyan]{logger.txt_path}[/]" if logger else ""
    console.print(Panel(
        f"[bold]CLI 代码助手[/]  🛠️\n"
        f"工作目录（沙箱）: [cyan]{workspace}[/]\n"
        f"输入需求让我写/改代码；输入 [bold]exit[/] 退出。{log_line}",
        border_style="green",
    ))

    messages = []  # 跨轮共享 → 多轮记忆
    while True:
        try:
            user = console.input("\n[bold blue]你 >[/] ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not user:
            continue
        if user.lower() in ("exit", "quit", "q"):
            break

        messages = messages + [HumanMessage(content=user)]
        messages = run_turn(app, messages, workspace)

    console.print("\n[dim]再见 👋[/]")


if __name__ == "__main__":
    main()
