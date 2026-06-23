"""手搭的同步 ReAct 循环 + 护栏（危险操作确认 + 步数上限）。"""

from langchain_core.messages import SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph

from .prompt import SYSTEM_PROMPT
from .state import AgentState
from .tools import DANGEROUS_TOOLS, make_tools


def build_agent(llm, workspace: str, confirm_fn=None, max_steps: int = 25,
                logger=None, system_prompt: str = None, tool_names=None, tools=None):
    """构建并编译一个 agent 图。

    参数：
        llm: 已配置好的 Chat 模型
        workspace: 沙箱工作目录（绝对路径）
        confirm_fn: 危险操作确认回调 fn(tool_name, args) -> bool。
                    None 表示自动批准（S2 测试用）。
        max_steps: 最大思考步数护栏，防死循环。
        logger: 交互日志记录器（InteractionLogger），None 表示不记录。
        system_prompt: 自定义系统提示词。None 用默认。多 agent 里每个专才传不同的。
        tool_names: 限定文件工具子集（如 Reviewer 只读）。None 给全部 4 个。
        tools: 直接指定工具列表，优先级高于 tool_names。
               主管 agent 用这个传入 dispatch_coder/dispatch_reviewer 等"派工人"工具。
    """
    sys_prompt = system_prompt or SYSTEM_PROMPT
    if tools is None:
        tools = make_tools(workspace, only=tool_names)
    tools_by_name = {t.name: t for t in tools}
    llm_with_tools = llm.bind_tools(tools)

    # ---------- 节点 1：agent（LLM 思考）----------
    def agent_node(state: AgentState):
        # 第一次进来时在最前面注入系统提示词
        messages = state["messages"]
        if not any(isinstance(m, SystemMessage) for m in messages):
            messages = [SystemMessage(content=sys_prompt)] + messages
        response = llm_with_tools.invoke(messages)
        if logger is not None:
            logger.log_llm_call(messages, response)
        return {
            "messages": [response],
            "step_count": state.get("step_count", 0) + 1,
        }

    # ---------- 节点 2：tools（执行工具调用 + 护栏）----------
    def tools_node(state: AgentState):
        last = state["messages"][-1]
        results = []
        for call in last.tool_calls:
            name, args, call_id = call["name"], call["args"], call["id"]
            # 护栏：危险操作先问用户
            if name in DANGEROUS_TOOLS and confirm_fn is not None:
                if not confirm_fn(name, args):
                    if logger is not None:
                        logger.log_tool(name, args, "用户拒绝了这次操作。", approved=False)
                    results.append(ToolMessage(
                        content="用户拒绝了这次操作。",
                        tool_call_id=call_id,
                    ))
                    continue
            # 执行工具
            tool = tools_by_name.get(name)
            if tool is None:
                output = f"未知工具：{name}"
            else:
                output = tool.invoke(args)
            if logger is not None:
                logger.log_tool(name, args, output, approved=True)
            results.append(ToolMessage(content=str(output), tool_call_id=call_id))
        return {"messages": results}

    # ---------- 条件边：agent 之后该去哪 ----------
    def route_after_agent(state: AgentState):
        last = state["messages"][-1]
        # 超出步数上限 → 强制结束（护栏）
        if state.get("step_count", 0) >= max_steps:
            return END
        # LLM 还要调用工具 → 去 tools 节点
        if getattr(last, "tool_calls", None):
            return "tools"
        # LLM 没有工具调用 → 任务完成
        return END

    # ---------- 组装图 ----------
    graph = StateGraph(AgentState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tools_node)
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", route_after_agent, {"tools": "tools", END: END})
    graph.add_edge("tools", "agent")
    return graph.compile()
