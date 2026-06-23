"""单 agent 的 LangGraph 状态定义。"""

from typing import Annotated, TypedDict

from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    messages: Annotated[list, add_messages]   # 对话历史 + 工具结果
    workspace: str                            # 沙箱根目录
    step_count: int                           # 步数（防死循环护栏）
