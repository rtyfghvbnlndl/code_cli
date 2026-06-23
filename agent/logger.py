"""交互日志：记录每次 LLM 调用与工具执行，输出 .log（人读）和 .jsonl（程序读）。"""

import json
import threading
from datetime import datetime
from pathlib import Path

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
)


def _msg_to_dict(msg) -> dict:
    """把一条 LangChain 消息转成可序列化的 dict。"""
    if isinstance(msg, SystemMessage):
        role = "system"
    elif isinstance(msg, HumanMessage):
        role = "human"
    elif isinstance(msg, AIMessage):
        role = "ai"
    elif isinstance(msg, ToolMessage):
        role = "tool"
    else:
        role = msg.__class__.__name__
    d = {"role": role, "content": msg.content}
    if isinstance(msg, AIMessage) and msg.tool_calls:
        d["tool_calls"] = [
            {"name": tc["name"], "args": tc["args"]} for tc in msg.tool_calls
        ]
    if isinstance(msg, ToolMessage):
        d["tool_call_id"] = msg.tool_call_id
    return d


class InteractionLogger:
    def __init__(self, log_dir: str = "logs"):
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.txt_path = Path(log_dir) / f"session_{stamp}.log"
        self.jsonl_path = Path(log_dir) / f"session_{stamp}.jsonl"
        self.llm_call_count = 0
        self._lock = threading.Lock()   # S4 并发时多个 coder 同时写日志，加锁防错乱
        self._txt(f"===== Agent 会话开始 {datetime.now():%Y-%m-%d %H:%M:%S} =====")

    # ---------- 对外接口 ----------

    def log_llm_call(self, messages_in: list, response: AIMessage):
        """记录一次 LLM 调用：输入的完整上下文 + 输出。"""
        with self._lock:
            self.llm_call_count += 1
            n = self.llm_call_count
        ts = datetime.now()

        # ---- 文本日志（人看）----
        lines = [
            "",
            "=" * 80,
            f"[{ts:%H:%M:%S}] LLM 调用 #{n}   输入 {len(messages_in)} 条消息",
            "=" * 80,
            "--- 输入上下文 ---",
        ]
        for m in messages_in:
            lines.append(self._render_msg(m))
        lines.append("--- LLM 输出 ---")
        lines.append(self._render_msg(response))
        usage = self._extract_usage(response)
        if usage:
            lines.append(f"--- token 用量 --- {usage}")
        self._txt("\n".join(lines))

        # ---- 结构化日志（程序看）----
        self._jsonl({
            "event": "llm_call",
            "n": n,
            "ts": ts.isoformat(),
            "input": [_msg_to_dict(m) for m in messages_in],
            "output": _msg_to_dict(response),
            "usage": usage,
        })

    def log_tool(self, name: str, args: dict, result: str, approved: bool = True):
        """记录一次工具执行。"""
        ts = datetime.now()
        status = "" if approved else "（被用户拒绝）"
        self._txt(
            f"\n[{ts:%H:%M:%S}] 🔧 工具 {name}{status}\n"
            f"    入参: {json.dumps(args, ensure_ascii=False)}\n"
            f"    结果: {self._truncate(str(result), 500)}"
        )
        self._jsonl({
            "event": "tool",
            "ts": ts.isoformat(),
            "name": name,
            "args": args,
            "approved": approved,
            "result": str(result),
        })

    # ---------- 内部辅助 ----------

    def _render_msg(self, msg) -> str:
        d = _msg_to_dict(msg)
        role = d["role"].upper()
        head = f"  [{role}] "
        body = self._truncate(str(d.get("content", "")), 1500)
        out = head + (body if body else "(无文字)")
        for tc in d.get("tool_calls", []):
            args = json.dumps(tc["args"], ensure_ascii=False)
            out += f"\n        ↳ 调用 {tc['name']}({self._truncate(args, 500)})"
        return out

    @staticmethod
    def _extract_usage(response) -> dict | None:
        usage = getattr(response, "usage_metadata", None)
        if usage:
            return {
                "input_tokens": usage.get("input_tokens"),
                "output_tokens": usage.get("output_tokens"),
                "total_tokens": usage.get("total_tokens"),
            }
        return None

    @staticmethod
    def _truncate(s: str, n: int) -> str:
        return s if len(s) <= n else s[:n] + f"...(共{len(s)}字符，已截断)"

    def _txt(self, text: str):
        with self._lock:
            with open(self.txt_path, "a", encoding="utf-8") as f:
                f.write(text + "\n")

    def _jsonl(self, obj: dict):
        with self._lock:
            with open(self.jsonl_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(obj, ensure_ascii=False) + "\n")
