"""固定流程 workflow：review / tdd / debug / refactor（步骤由代码写死），select_workflow 挑流程。"""

import time

from langchain_core.messages import HumanMessage, SystemMessage

from agent.async_team import run_coder_async, run_reviewer_async


async def _step_coder(emit, name, desc, coder, tools, task_text, logger):
    """跑一步 coder：发 step 事件、流式回传内部调用、计时后发 timing 事件。"""
    emit("step", (name, desc))
    t = time.time()
    on_msg = lambda msg: emit("submsg", ("coder", msg))
    await run_coder_async(coder, tools, task_text, logger=logger, on_msg=on_msg)
    emit("timing", (name, time.time() - t))


async def _step_reviewer(emit, name, desc, reviewer, tools, task_text, logger):
    emit("step", (name, desc))
    t = time.time()
    on_msg = lambda msg: emit("submsg", ("reviewer", msg))
    review, approved = await run_reviewer_async(reviewer, tools, task_text, logger=logger, on_msg=on_msg)
    emit("timing", (name, time.time() - t))
    return review, approved


async def wf_review(llms, coder_tools, reviewer_tools, task, on_event=None, logger=None, max_rounds=3):
    """实现 → 独立审查 → 按意见修复 → 重审（固定流水线）。"""
    emit = on_event or (lambda *a, **k: None)
    coder, reviewer = llms["coder"], llms["reviewer"]
    await _step_coder(emit, "实现", "程序员实现需求并自测", coder, coder_tools,
                      f"实现以下需求，写完用 run_command 运行验证：\n\n{task}", logger)
    approved = False
    for rnd in range(1, max_rounds + 1):
        review, approved = await _step_reviewer(
            emit, f"审查·第{rnd}轮", "独立审查员把关（会实际跑测试）", reviewer, reviewer_tools,
            f"审查工作区代码是否满足下面需求，必须实际跑测试验证：\n\n{task}", logger)
        emit("review", (rnd, approved, review))
        if approved:
            break
        await _step_coder(emit, f"修复·第{rnd}轮", "按审查意见修复", coder, coder_tools,
                          f"按以下审查意见逐条修复，并重新运行验证：\n\n{review}\n\n原需求：\n{task}", logger)
    emit("done", approved)
    return approved


async def wf_tdd(llms, coder_tools, reviewer_tools, task, on_event=None, logger=None):
    """先写测试 → 再实现到测试全过（测试驱动）。"""
    emit = on_event or (lambda *a, **k: None)
    coder = llms["coder"]
    await _step_coder(emit, "写测试", "先写测试，用 assert 定义期望行为", coder, coder_tools,
                      f"为以下需求【先写测试文件】(test_*.py)，用 assert 把期望行为定义清楚，**先不要写实现**：\n\n{task}", logger)
    await _step_coder(emit, "实现", "写实现让测试全部通过", coder, coder_tools,
                      f"现在编写实现代码，让刚才的测试全部通过。务必用 run_command 跑测试，失败就改，直到全绿。\n\n原需求：\n{task}", logger)
    emit("done", True)
    return True


async def wf_debug(llms, coder_tools, reviewer_tools, task, on_event=None, logger=None):
    """实现 → 运行 → 报错修复（循环）→ 跑通。轻量、快。"""
    emit = on_event or (lambda *a, **k: None)
    await _step_coder(emit, "实现+跑通", "实现并反复运行修复直到跑通", llms["coder"], coder_tools,
                      f"实现以下需求；写完务必用 run_command 运行，报错就读错误、定位、修复，循环直到真正跑通：\n\n{task}", logger)
    emit("done", True)
    return True


async def wf_refactor(llms, coder_tools, reviewer_tools, task, on_event=None, logger=None):
    """读现有代码 → 重构改进 → 跑测试确保功能不变 → 审查。"""
    emit = on_event or (lambda *a, **k: None)
    coder, reviewer = llms["coder"], llms["reviewer"]
    await _step_coder(emit, "重构", "保持功能不变地改进现有代码", coder, coder_tools,
                      f"先阅读工作区现有相关代码理解现状，然后按要求重构改进，**保持原有功能不变**；"
                      f"改完用 run_command 跑现有测试确保没破坏。\n\n要求：\n{task}", logger)
    review, approved = await _step_reviewer(
        emit, "审查", "独立审查改动（跑测试确认功能没破坏）", reviewer, reviewer_tools,
        f"审查重构后的代码：功能是否保持、改进是否到位、测试是否仍通过（请实际跑）：\n\n{task}", logger)
    emit("review", (1, approved, review))
    emit("done", approved)
    return approved


# 名称 → (说明, 异步函数)
WORKFLOWS = {
    "review": ("实现→独立审查→修复(循环)，质量把关", wf_review),
    "tdd": ("先写测试→再实现到全过，测试驱动", wf_tdd),
    "debug": ("实现→运行→修复(循环)→跑通，轻量快速", wf_debug),
    "refactor": ("读现有→重构改进→验证功能不变", wf_refactor),
}

SELECTOR_PROMPT = """从以下固定流程里选一个最适合该任务的，只能选一个：
- review：从零实现一个功能/算法，需要质量把关（实现→审查→修复）
- tdd：对正确性要求高、适合先定义测试再实现（先写测试→再实现）
- debug：简单直接实现并跑通即可，不必审查（实现→运行→修复）
- refactor：改进/重构【已存在】的代码，要保持功能不变（读现有→重构→验证）

简要说一句理由，最后【单独一行】输出：WF: review / WF: tdd / WF: debug / WF: refactor"""


def select_workflow(llm, task: str) -> tuple[str, str]:
    """挑一个 workflow。返回 (name, 理由)。"""
    resp = llm.invoke([
        SystemMessage(content=SELECTOR_PROMPT),
        HumanMessage(content=f"任务：{task}"),
    ]).content
    up = resp.upper()
    for n in WORKFLOWS:
        if f"WF: {n.upper()}" in up:
            return n, resp
    for n in WORKFLOWS:
        if n.upper() in up:
            return n, resp
    return "review", resp   # 默认走 review
