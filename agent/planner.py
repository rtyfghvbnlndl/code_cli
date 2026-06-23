"""结构化规划器：把需求拆成模块计划（id/file/depends_on/contract/task），并按依赖算出并行批次。"""

import json
import re

from langchain_core.messages import HumanMessage, SystemMessage

PLANNER_PROMPT = """你是软件架构师，负责把开发需求拆成可分工的模块计划。

请输出一个 JSON 对象，格式严格如下：
{
  "modules": [
    {
      "id": "模块短标识(英文,如 storage)",
      "file": "归属文件名(如 storage.py)",
      "depends_on": ["它依赖的其它模块id列表,无依赖则空数组"],
      "contract": "这个模块对外暴露的接口契约——有哪些函数/类、签名、用途。要具体到函数名和参数，因为别的模块要照这个来调用它。",
      "task": "给程序员的具体实现任务描述"
    }
  ]
}

拆解原则：
1. 按职责拆成相对独立的模块，每个模块一个文件。
2. **接口契约要写清楚函数签名**（别的模块靠它对接，含糊会导致拼不起来）。
3. 依赖关系如实标注：A 用到 B 的函数，则 A depends_on B。
4. 测试文件也算一个模块，依赖被测模块。
5. 模块不要拆太碎，2~5 个为宜。

【格式硬性要求】每个字段的值必须是【单行字符串】，禁止换行、禁止把一个字符串拆成多段拼接
（不要写成 "abc"\n"def" 这种）。contract 用一行精简文字描述函数签名即可。

只输出 JSON，不要其它解释文字。"""


def _extract_json(text: str) -> dict:
    """从 LLM 回复里抠出 JSON 并尽力修复常见错误。"""
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        raise ValueError(f"规划器没有返回 JSON：{text[:200]}")
    s = m.group(0)
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        # 修复 LLM 常犯的"相邻字符串拼接"：  "abc"\n  "def"  →  "abcdef"
        # （只在两个引号之间纯为换行+空白时合并，避免误伤 "k": "v"）
        repaired = re.sub(r'"\s*\n\s*"', "", s)
        return json.loads(repaired)


def make_plan(llm, task: str) -> list[dict]:
    """调用规划器，返回模块列表（每个是含 id/file/depends_on/contract/task 的 dict）。"""
    resp = llm.invoke([
        SystemMessage(content=PLANNER_PROMPT),
        HumanMessage(content=f"需求：{task}"),
    ]).content
    data = _extract_json(resp)
    modules = data.get("modules", [])
    # 规整：保证字段齐全
    for m in modules:
        m.setdefault("depends_on", [])
        m.setdefault("contract", "")
        m.setdefault("file", f"{m.get('id', 'module')}.py")
    return modules


def compute_batches(modules: list[dict]) -> list[list[dict]]:
    """按依赖关系拓扑分层。返回批次列表，同一批次内的模块互不依赖、可并行。

    例：storage(无依赖) | todo(依赖storage) | test(依赖todo)
        → 批次 [[storage], [todo], [test]]
        若还有个 utils(无依赖)，则 [[storage, utils], [todo], [test]]
    """
    by_id = {m["id"]: m for m in modules}
    done = set()           # 已排进批次的模块 id
    batches = []
    remaining = list(modules)

    while remaining:
        # 本层：所有依赖都已满足的模块
        layer = [m for m in remaining
                 if all(dep in done for dep in m.get("depends_on", []) if dep in by_id)]
        if not layer:
            # 依赖死锁（循环依赖或依赖不存在）→ 剩下的全塞进最后一层，避免死循环
            batches.append(remaining)
            break
        batches.append(layer)
        for m in layer:
            done.add(m["id"])
        remaining = [m for m in remaining if m["id"] not in done]

    return batches
