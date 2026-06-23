"""原生工具（list_dir/read_file/write_file/run_command）+ 沙箱越界拒绝。"""

import os
import subprocess
from pathlib import Path

from langchain_core.tools import tool

DANGEROUS_TOOLS = {"write_file", "run_command"}


def _resolve_in_workspace(workspace: str, rel_path: str) -> Path:
    """把相对路径解析为 workspace 内绝对路径，越界则抛错。"""
    ws = Path(workspace).resolve()
    target = (ws / rel_path).resolve()
    # 校验 target 确实在 ws 之内（防止 ../../ 逃逸）
    if ws != target and ws not in target.parents:
        raise ValueError(f"拒绝越界访问：'{rel_path}' 超出了工作目录沙箱")
    return target


def make_tools(workspace: str, only=None):
    """工厂：返回绑定到指定 workspace 的工具列表。

    only: 可选的工具名列表，只返回这些工具（用于给 sub-agent 限定权限，
          如 Reviewer 只给 ['list_dir', 'read_file'] 实现只读）。None 返回全部。
    """

    @tool
    def list_dir(path: str = ".") -> str:
        """列出工作目录下某个子目录的文件和文件夹。path 为相对工作目录的路径，默认为根目录。"""
        try:
            target = _resolve_in_workspace(workspace, path)
            if not target.exists():
                return f"路径不存在：{path}"
            if not target.is_dir():
                return f"不是目录：{path}"
            entries = []
            for p in sorted(target.iterdir()):
                mark = "/" if p.is_dir() else ""
                entries.append(f"{p.name}{mark}")
            return "\n".join(entries) if entries else "(空目录)"
        except Exception as e:
            return f"错误：{e}"

    @tool
    def read_file(path: str) -> str:
        """读取工作目录内某个文件的全部内容。path 为相对工作目录的路径。"""
        try:
            target = _resolve_in_workspace(workspace, path)
            if not target.exists():
                return f"文件不存在：{path}"
            return target.read_text(encoding="utf-8")
        except Exception as e:
            return f"错误：{e}"

    @tool
    def write_file(path: str, content: str) -> str:
        """把内容写入工作目录内的文件（覆盖写）。会自动创建中间目录。path 为相对工作目录的路径。"""
        try:
            target = _resolve_in_workspace(workspace, path)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
            return f"已写入 {path}（{len(content)} 字符）"
        except Exception as e:
            return f"错误：{e}"

    @tool
    def run_command(command: str) -> str:
        """在工作目录内执行一条 shell 命令（如运行脚本、跑测试）。返回 stdout+stderr。"""
        try:
            ws = Path(workspace).resolve()
            result = subprocess.run(
                command,
                shell=True,
                cwd=str(ws),
                capture_output=True,
                text=True,
                timeout=60,
                encoding="utf-8",
                errors="replace",
            )
            out = (result.stdout or "") + (result.stderr or "")
            out = out.strip() or "(无输出)"
            # 截断超长输出，防止撑爆上下文
            if len(out) > 4000:
                out = out[:4000] + "\n...(输出过长已截断)"
            return f"[退出码 {result.returncode}]\n{out}"
        except subprocess.TimeoutExpired:
            return "错误：命令执行超时（>60秒）"
        except Exception as e:
            return f"错误：{e}"

    all_tools = [list_dir, read_file, write_file, run_command]
    if only is not None:
        all_tools = [t for t in all_tools if t.name in only]
    return all_tools
