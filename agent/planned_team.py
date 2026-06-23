"""规划执行器（同步版）：按批次派 Coder 并发实现，收齐后对失败模块 replan 重试。"""

import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from langchain_core.messages import HumanMessage, SystemMessage

from agent.planner import compute_batches, make_plan
from agent.specialists import run_coder


def build_coder_task(module: dict, dep_modules: list[dict], extra: str = "") -> str:
    """给某个模块的 Coder 拼任务：本模块要求 + 自己的契约 + 依赖们的契约。"""
    parts = [
        f"你负责实现模块 [{module['id']}]，**只写入文件 {module['file']}**，不要改其它文件。",
        f"\n【本模块要做什么】\n{module['task']}",
        f"\n【你必须遵守的接口契约】（其它模块会照这个签名调用你，务必一致）\n{module['contract']}",
    ]
    if dep_modules:
        lines = [f"- {d['id']} ({d['file']}): {d['contract']}" for d in dep_modules]
        parts.append("\n【你依赖的模块（已实现，照此契约调用它们）】\n" + "\n".join(lines))
    if extra:
        parts.append(f"\n{extra}")
    parts.append(
        "\n实现后尽量用 run_command 运行验证。最后【单独一行】报告状态，三选一：\n"
        "STATUS: DONE\n"
        "STATUS: BLOCKED: <缺少什么导致你无法继续>\n"
        "STATUS: FAILED: <你尝试了但失败的原因>"
    )
    return "\n".join(parts)


def parse_status(report: str) -> tuple[str, str]:
    """从 Coder 报告里解析 (status, detail)。status ∈ DONE/BLOCKED/FAILED。"""
    up = report.upper()
    for s in ("BLOCKED", "FAILED", "DONE"):
        key = f"STATUS: {s}"
        if key in up:
            idx = up.index(key)
            detail = report[idx + len(key):].strip(": \n")
            return s, detail
    return "DONE", "(未显式标注状态，默认按完成处理)"


REPLAN_PROMPT = """你是软件开发主管。一个模块的实现失败/受阻了，请你给程序员一份更具体、能解决问题的修复指引。

原始需求：{task}
模块：{id}（文件 {file}）
它要遵守的契约：{contract}
失败状态与原因：{status} —— {detail}

请直接输出【给程序员的修复指引】（一两句具体建议，针对性解决上面的原因），不要其它解释。"""


def _replan(llm, module, status, detail, task) -> str:
    """master 对失败模块重规划，产出一段修复指引（解读A：收齐后才做）。"""
    prompt = REPLAN_PROMPT.format(
        task=task, id=module["id"], file=module["file"],
        contract=module.get("contract", ""), status=status, detail=detail,
    )
    return llm.invoke([SystemMessage(content=prompt)]).content


def _dispatch_one(llm, workspace, module, dep_modules, logger, extra=""):
    """跑一个 Coder 实现一个模块，返回 (module, status, report, detail)。线程安全。"""
    report = run_coder(llm, workspace, build_coder_task(module, dep_modules, extra), logger=logger)
    status, detail = parse_status(report)
    return module, status, report, detail


def run_planned_team(llm, workspace: str, task: str, on_event=None, logger=None,
                     max_workers: int = 4, max_retries: int = 1):
    """规划 → 按批次并发派 Coder → 收齐后对失败模块 replan 重试。

    返回 (modules, batches, results)，results: id -> (status, report)。
    max_workers: 批次内并发度（1=退化为串行，便于对比）。
    max_retries: 每个失败模块的 replan 重试次数。
    """
    emit = on_event or (lambda *a, **k: None)

    modules = make_plan(llm, task)
    batches = compute_batches(modules)
    emit("plan", (modules, batches))

    by_id = {m["id"]: m for m in modules}
    results: dict[str, tuple[str, str]] = {}

    def deps_of(m):
        return [by_id[d] for d in m.get("depends_on", []) if d in by_id]

    for bi, batch in enumerate(batches, 1):
        # 分出可跑的 vs 因依赖失败要跳过的
        runnable, skipped = [], []
        for m in batch:
            bad = [d for d in m.get("depends_on", []) if d in by_id and results.get(d, ("", ""))[0] != "DONE"]
            (skipped if bad else runnable).append((m, bad))

        emit("batch_start", (bi, batch, len(runnable), max_workers))

        for m, bad in skipped:
            results[m["id"]] = ("SKIPPED", f"依赖未完成: {bad}")
            emit("module_done", (m, "SKIPPED", f"依赖未完成: {bad}", False))

        # ---- S4：批次内并发执行 ----
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = {pool.submit(_dispatch_one, llm, workspace, m, deps_of(m), logger): m
                    for m, _ in runnable}
            for fut in as_completed(futs):           # 谁先完成先处理（主线程，打印不乱）
                m, status, report, detail = fut.result()
                results[m["id"]] = (status, report)
                emit("module_done", (m, status, detail, False))
        elapsed = time.time() - t0
        emit("batch_end", (bi, len(runnable), elapsed))

        # ---- S3：收齐后对失败模块 replan 重试（解读A）----
        for m, _ in runnable:
            for attempt in range(max_retries):
                status = results[m["id"]][0]
                if status in ("DONE", "SKIPPED"):
                    break
                detail = parse_status(results[m["id"]][1])[1]
                emit("replan", (m, status, detail))
                guide = _replan(llm, m, status, detail, task)
                _, status2, report2, detail2 = _dispatch_one(
                    llm, workspace, m, deps_of(m), logger,
                    extra=f"【上次失败，主管的修复指引】{guide}")
                results[m["id"]] = (status2, report2)
                emit("module_done", (m, status2, detail2, True))

    emit("summary", results)
    return modules, batches, results
