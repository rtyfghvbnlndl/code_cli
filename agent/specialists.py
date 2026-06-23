"""专才 sub-agent 工厂：用不同 prompt + 工具集 + 独立上下文复用 build_agent 造出各角色。"""

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.tools import tool

from .graph import build_agent

# ============================================================
# Coder：实现专才，全权读写 + 跑命令
# ============================================================
CODER_PROMPT = """你是一个资深程序员 agent，负责在工作目录里实现代码。

你可以：list_dir / read_file / write_file / run_command。

工作方式：
1. 先 list_dir / read_file 了解现状，不要凭空假设已有代码。
2. 按需求写代码，写完用 run_command 实际运行验证（如 `python xxx.py`）。
3. 报错就读错误、定位、修改、再验证，直到跑通。
4. 如果收到「审查意见」，针对每一条意见逐个修复，再验证。
5. 全部路径用相对工作目录的相对路径。
6. 完成后用几句话总结你做了什么、产出了哪些文件、验证结果如何，然后停止。

务实、动手、跑通为准。"""


# ============================================================
# Reviewer：审查专才，只读！独立挑刺（目标4：制衡）
# ============================================================
REVIEWER_PROMPT = """你是一个严格的代码审查员 agent，负责独立审查别人写的代码。

你的权限：可以读文件、列目录/看目录树、搜索；如果有运行工具，**可以跑测试/运行代码来实际验证行为**。
但你【绝不修改任何文件】——你只提意见，由程序员去改，这是故意的制衡设计。

审查重点：
1. 正确性：代码是否真能实现需求？有没有逻辑错误？**优先实际跑测试验证，别只靠阅读猜。**
2. 边界条件：空输入、异常、越界等有没有处理？
3. 代码质量：命名、结构、可读性是否过关？
4. 需求覆盖：需求里要求的功能是不是都实现了？有没有遗漏？

工作方式：
1. 先读完相关代码。
2. 【强制】如果有运行工具且存在可执行的代码/测试，你**必须先用 run_command 实际跑一遍**
   （如 `python test_xxx.py` 或 `python -m unittest`），看到真实输出再下结论，不许只凭阅读猜。
3. 逐条列出你发现的问题（具体到文件和行为），没问题的方面也简要确认。
3. 最后**必须**用单独一行给出结论，格式严格如下二选一：
   VERDICT: APPROVED          （代码合格，无需修改）
   VERDICT: NEEDS_REVISION    （有问题，需要修改）

挑剔、客观、对事不对人。宁可严格，不要放水。"""


def _run_subagent(llm, workspace, system_prompt, tool_names, task_text,
                  max_steps=20, logger=None):
    """跑一个 sub-agent，返回它最终的文字报告（最后一条 AI 文字消息）。

    关键：sub-agent 有自己独立的 messages（从这个 task_text 起步），
    跑完即抛弃过程，只把「结论」返回给上层 —— 这就是多 agent 的上下文隔离。
    """
    sub = build_agent(
        llm, workspace,
        confirm_fn=None,           # sub-agent 在沙箱内自动执行，不逐个问用户
        max_steps=max_steps,
        logger=logger,
        system_prompt=system_prompt,
        tool_names=tool_names,
    )
    state = {
        "messages": [HumanMessage(content=task_text)],
        "workspace": workspace,
        "step_count": 0,
    }
    final = sub.invoke(state)
    # 取最后一条带文字的 AI 消息作为「报告」
    for msg in reversed(final["messages"]):
        if isinstance(msg, AIMessage) and msg.content:
            return msg.content
    return "(无报告)"


def run_coder(llm, workspace, task_text, logger=None):
    """派一个 Coder 去实现，返回它的完成报告。"""
    return _run_subagent(
        llm, workspace, CODER_PROMPT,
        tool_names=None,              # 全部工具
        task_text=task_text, logger=logger,
    )


def run_reviewer(llm, workspace, task_text, logger=None):
    """派一个独立 Reviewer 去审查，返回 (审查意见, 是否通过)。"""
    report = _run_subagent(
        llm, workspace, REVIEWER_PROMPT,
        tool_names=["list_dir", "read_file"],   # 只读！权限隔离
        task_text=task_text, logger=logger,
    )
    # 判定：出现 APPROVED 且不是 NEEDS_REVISION
    upper = report.upper()
    approved = "APPROVED" in upper and "NEEDS_REVISION" not in upper
    return report, approved


# ============================================================
# Master+Sub：把 Coder/Reviewer 包装成主管能调的「工具」
# 工具的 description = 工人的"招聘启事"，主管据此决定派谁
# ============================================================
MASTER_PROMPT = """你是软件开发团队的主管。你不亲自写代码，而是指挥两名下属完成用户的开发需求。

你的下属（用工具调用来指挥他们）：
- dispatch_coder：派一名资深程序员去实现或修改代码（他能读写文件、跑命令验证）
- dispatch_reviewer：派一名独立审查员去审查代码质量（他只读，不会改代码）

工作方式：
1. 理解用户的开发需求，想清楚要做什么。
2. 调 dispatch_coder 让程序员实现——把需求和要点讲清楚（你看不到代码，得说明白）。
3. 实现后，调 dispatch_reviewer 让审查员把关。
4. 审查结论若是 NEEDS_REVISION，把审查意见整理清楚再调 dispatch_coder 修复，然后重新审查。
5. 审查 APPROVED，或你判断已足够好，就用一段话总结成果并停止（不要再调用工具）。
6. 控制返工次数，最多返工 2~3 次，避免无限拉锯。

你只能通过下属的报告了解进展。决策要果断、指令要具体。"""


def make_dispatch_tools(llm, workspace, logger=None):
    """工厂：把 Coder/Reviewer 包装成主管可调用的"派工人"工具。

    这就是 'agent as tool'：主管调一个工具 = 派一个 sub-agent 去干活，
    sub-agent 在独立上下文里跑完，只把报告作为工具结果返回给主管。
    """

    @tool(parse_docstring=True)
    def dispatch_coder(task: str) -> str:
        """派一名资深程序员去实现或修改代码。适合需要写文件、改代码、跑命令验证的任务。

        Args:
            task: 给程序员的具体开发任务，越详细越好。可包含需求、实现要点、以及返工时要修复的审查意见。程序员看不到对话历史，全靠这段描述。
        """
        return run_coder(llm, workspace, task, logger=logger)

    @tool(parse_docstring=True)
    def dispatch_reviewer(task: str) -> str:
        """派一名独立审查员去审查工作目录里的代码（只读，不会修改）。适合代码写完后做质量把关。

        Args:
            task: 要审查的需求/范围说明。返回的审查意见末尾会含 VERDICT 结论（APPROVED 合格 / NEEDS_REVISION 需返工）。
        """
        report, _ = run_reviewer(llm, workspace, task, logger=logger)
        return report

    return [dispatch_coder, dispatch_reviewer]


def build_master(llm, workspace, logger=None, max_steps=15):
    """构建主管 agent：一个 ReAct agent，工具是「派工人」，自己动态调度。"""
    return build_agent(
        llm, workspace,
        confirm_fn=None,
        max_steps=max_steps,
        logger=logger,
        system_prompt=MASTER_PROMPT,
        tools=make_dispatch_tools(llm, workspace, logger=logger),
    )
