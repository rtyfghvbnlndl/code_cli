"""沙箱目录管理 + 申请扩展/切换的工具（变更记为 dirty，由 auto_cli 下一轮重连生效）。"""

import asyncio
from pathlib import Path

from langchain_core.tools import tool


class Sandbox:
    """持有当前沙箱状态：主目录 + 允许目录列表 + 待生效标记。"""

    def __init__(self, primary: str):
        self.primary = str(Path(primary).resolve())
        self.allowed = [self.primary]      # 第一个是主目录（run_command 的 cwd）
        self.dirty = False                 # True 表示有变更待重连生效
        self.last_mode = None              # 最近一次变更是 add 还是 switch（应用时用）

    def request(self, mode: str, path: str) -> str:
        """记录一次变更意图。mode: add 加目录 / switch 切主目录。返回解析后的绝对路径。"""
        p = str(Path(path).resolve())
        if mode == "switch":
            self.primary, self.allowed = p, [p]
        else:  # add
            if p not in self.allowed:
                self.allowed.append(p)
        self.dirty = True
        self.last_mode = mode
        return p

    def describe(self) -> str:
        return f"主目录 {self.primary}；允许访问 {len(self.allowed)} 个：" + " | ".join(self.allowed)


def make_sandbox_tool(sandbox: Sandbox, console):
    """造一个让 agent 申请改沙箱的工具，调用时弹人类 y/n 确认。"""

    @tool(parse_docstring=True)
    async def request_sandbox_access(path: str, mode: str = "add") -> str:
        """申请访问当前工作目录之外的文件或目录（需人类批准，下一轮对话生效）。

        Args:
            path: 想要访问的路径（文件或目录），尽量用绝对路径。
            mode: add 表示把该路径加入可访问范围；switch 表示把工作目录切换到该路径。
        """
        p = str(Path(path).resolve())
        console.print(f"\n[bold yellow]沙箱权限请求[/]  操作 {mode}  ->  [cyan]{p}[/]")
        ans = (await asyncio.to_thread(console.input, "  批准吗? [y/N] ")).strip().lower()
        if ans not in ("y", "yes"):
            return f"人类拒绝了对 {p} 的访问请求，请不要再访问它。"
        sandbox.request(mode, p)
        return (f"人类已批准（{mode} {p}），但沙箱【尚未】切换/扩展——会在用户的下一条消息时自动生效。"
                f"请如实告诉用户『已申请，请发送下一条指令我就能访问新目录』，"
                f"不要谎称已经切换完成，也不要在本轮尝试访问它。")

    return request_sandbox_access
