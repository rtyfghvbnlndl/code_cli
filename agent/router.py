"""任务路由：一次轻量 LLM 分类，决定走 solo / workflow / plan。"""

from langchain_core.messages import HumanMessage, SystemMessage

ROUTER_PROMPT = """你是一个任务路由器，判断下面的开发需求该用哪种策略执行，三选一：

SOLO —— 简单、单一、明确：写一个函数、一个小文件、一个小工具、小修改。一个程序员独立就能快速搞定。

PLAN —— 多模块/多文件的项目，能明显拆成几个【相对独立】的模块或文件分工实现（比如"做个应用，分存储/逻辑/界面几个模块"、"做个库带多个功能模块"）。适合先定接口、再并行实现。

WORKFLOW —— 复杂但聚焦：主要是【一个】核心交付物（一个算法/一个文件/一个功能），不好拆成独立模块，但要按一条固定流程保证质量（实现→审查→修复、测试驱动、重构等）。

判断要点：
- 越简单 → SOLO
- 能拆成多个独立模块/文件的项目 → PLAN
- 单一核心但要走流程把质量做扎实 → WORKFLOW

先简要说一句理由，再在最后**单独一行**输出：ROUTE: SOLO 或 ROUTE: PLAN 或 ROUTE: WORKFLOW"""


def route_task(llm, task: str) -> tuple[str, str]:
    """对任务分类。返回 (route, 完整理由文本)，route ∈ {'solo','workflow','plan'}。"""
    resp = llm.invoke([
        SystemMessage(content=ROUTER_PROMPT),
        HumanMessage(content=f"需求：{task}"),
    ]).content
    upper = resp.upper()
    # 优先认显式的 ROUTE: 行
    for r in ("PLAN", "WORKFLOW", "SOLO"):
        if f"ROUTE: {r}" in upper:
            return r.lower(), resp
    # 兜底：哪个词出现用哪个；都没有默认 solo（保守省钱）
    for r in ("PLAN", "WORKFLOW"):
        if r in upper:
            return r.lower(), resp
    return "solo", resp
