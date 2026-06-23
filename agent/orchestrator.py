"""多 agent 编排层（Supervisor，workflow 版）：plan → code → review，不通过则带意见打回。"""

from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from .specialists import run_coder, run_reviewer


class TeamState(TypedDict):
    task: str            # 原始需求
    plan: str            # Supervisor 拆出的实现方案（文本计划）
    code_report: str     # Coder 最近一次的完成报告
    review: str          # Reviewer 最近一次的审查意见
    approved: bool       # Reviewer 是否通过
    round: int           # 制衡循环轮数（护栏）
    workspace: str


def build_team(llm, max_rounds: int = 3, logger=None, on_event=None):
    """构建并编译多 agent 团队图。

    on_event(stage, payload): 可选回调，用于 CLI 实时展示每个阶段的进展。
    max_rounds: 制衡循环最大轮数护栏，防 Coder/Reviewer 反复拉锯。
    """

    def emit(stage, payload):
        if on_event:
            on_event(stage, payload)

    # ---------- 节点1：plan（Supervisor 轻量规划）----------
    def plan_node(state: TeamState):
        emit("plan_start", state["task"])
        prompt = (
            "你是软件项目主管。请把下面的开发需求拆解成一个简洁的实现方案："
            "要做哪些文件/模块、各自职责、关键点。用要点列出，不要写代码。\n\n"
            f"需求：{state['task']}"
        )
        plan = llm.invoke(prompt).content
        emit("plan_done", plan)
        return {"plan": plan, "round": 0}

    # ---------- 节点2：code（派 Coder 实现）----------
    def code_node(state: TeamState):
        rnd = state.get("round", 0) + 1
        emit("code_start", rnd)
        # 组装给 Coder 的任务：需求 + 计划 +（若有）上一轮审查意见
        parts = [
            f"开发需求：\n{state['task']}",
            f"\n实现方案（主管给的）：\n{state['plan']}",
        ]
        if state.get("review"):
            parts.append(
                f"\n⚠️ 上一轮代码审查发现了以下问题，请逐条修复：\n{state['review']}"
            )
        task_text = "\n".join(parts)
        report = run_coder(llm, state["workspace"], task_text, logger=logger)
        emit("code_done", report)
        return {"code_report": report, "round": rnd}

    # ---------- 节点3：review（独立 Reviewer 审查）----------
    def review_node(state: TeamState):
        emit("review_start", None)
        task_text = (
            f"请审查工作目录里的代码是否满足以下需求，并独立挑出问题。\n\n"
            f"原始需求：\n{state['task']}\n\n"
            f"程序员的完成报告（仅供参考，以你实际读到的代码为准）：\n{state['code_report']}"
        )
        review, approved = run_reviewer(llm, state["workspace"], task_text, logger=logger)
        emit("review_done", {"review": review, "approved": approved})
        return {"review": review, "approved": approved}

    # ---------- 条件边：审查之后去哪 ----------
    def route_after_review(state: TeamState):
        if state.get("approved"):
            return END                       # 通过 → 完成
        if state.get("round", 0) >= max_rounds:
            return END                       # 超轮数护栏 → 强制结束
        return "code"                        # 不通过 → 打回重写（带审查意见）

    # ---------- 组装 ----------
    graph = StateGraph(TeamState)
    graph.add_node("plan", plan_node)
    graph.add_node("code", code_node)
    graph.add_node("review", review_node)
    graph.add_edge(START, "plan")
    graph.add_edge("plan", "code")
    graph.add_edge("code", "review")
    graph.add_conditional_edges("review", route_after_review, {"code": "code", END: END})
    return graph.compile()
