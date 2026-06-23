"""异步 ReAct agent：工具可混用 MCP 工具与原生 run_command。"""

from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph

import tracing
from .state import AgentState


def _ser(messages):
    """把消息列表简化成可序列化的 [{role, content}]（给 Langfuse input 用）。"""
    return [{"role": m.__class__.__name__, "content": str(m.content)[:1500]} for m in messages]


def _out(response):
    """AIMessage → 可序列化输出（含工具调用名）。"""
    d = {"content": response.content}
    if getattr(response, "tool_calls", None):
        d["tool_calls"] = [tc["name"] for tc in response.tool_calls]
    return d


def _to_text(output):
    """把工具返回统一成纯文本：MCP 返回 [{'type':'text','text':...}] → 取 text；其余 str()。"""
    if isinstance(output, list):
        parts = [b.get("text", "") for b in output if isinstance(b, dict)]
        joined = "\n".join(p for p in parts if p)
        return joined or str(output)
    return str(output)


def build_async_agent(llm, tools, system_prompt: str, max_steps: int = 25, logger=None,
                      agent_name: str = "agent"):
    """构建一个异步 ReAct agent。tools 可以是 MCP 工具和原生工具的混合列表。

    agent_name: 给 Langfuse 追踪里 generation 命名用（如 solo/coder/reviewer）。
    """
    tools_by_name = {t.name: t for t in tools}
    llm_with_tools = llm.bind_tools(tools)

    async def agent_node(state: AgentState):
        messages = state["messages"]
        if not any(isinstance(m, SystemMessage) for m in messages):
            messages = [SystemMessage(content=system_prompt)] + messages
        response = await llm_with_tools.ainvoke(messages)
        if logger is not None:
            logger.log_llm_call(messages, response)
        tracing.log_generation(
            name=agent_name,
            model=(response.response_metadata or {}).get("model_name", ""),
            input=_ser(messages), output=_out(response),
            usage_metadata=getattr(response, "usage_metadata", None),
        )
        return {"messages": [response], "step_count": state.get("step_count", 0) + 1}

    async def tools_node(state: AgentState):
        last = state["messages"][-1]
        results = []
        for call in last.tool_calls:
            name, args, call_id = call["name"], call["args"], call["id"]
            tool = tools_by_name.get(name)
            if tool is None:
                output = f"未知工具：{name}"
            else:
                try:
                    output = await tool.ainvoke(args)   # MCP 工具异步调用
                except Exception as e:
                    output = f"工具执行出错：{e}"
            text = _to_text(output)
            if logger is not None:
                logger.log_tool(name, args, text)
            tracing.log_tool(name, args, text)
            results.append(ToolMessage(content=text, tool_call_id=call_id))
        return {"messages": results}

    def route_after_agent(state: AgentState):
        last = state["messages"][-1]
        if state.get("step_count", 0) >= max_steps:
            return END
        if getattr(last, "tool_calls", None):
            return "tools"
        return END

    graph = StateGraph(AgentState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tools_node)
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", route_after_agent, {"tools": "tools", END: END})
    graph.add_edge("tools", "agent")
    return graph.compile()
