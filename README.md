# mulit-agent

> 用 LangChain + LangGraph 从零构建的多智能体命令行代码助手 —— 任务路由 · 多 agent 协作 · MCP 工具 · 三层记忆。

![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/LangGraph-1.2-FF6F00)
![LangChain](https://img.shields.io/badge/LangChain-1.3-1C3C3C)
![MCP](https://img.shields.io/badge/MCP-Model_Context_Protocol-6E56CF)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

一个跑在命令行里、能读写代码 / 跑测试 / 看网页的 AI 编程助手。它会**先判断任务该用什么策略**，再分流到「单 agent 快速干 / 固定工作流保质量 / 并行团队搭项目」，并带有**会话 · 工作 · 长期**三层记忆，支持多轮、跨模式接力完成一个任务。

---

## ✨ 特性

- **🧭 任务路由分级** —— 轻量分类把需求分到 `solo / workflow / plan` 三种执行策略，简单任务不动用重型团队（实测简单任务调用次数从 ~23 次降到 ~4 次）。
- **🤝 多智能体协作** —— Supervisor 编排「程序员 + 独立审查员」；审查员只读、强制跑测试验证，与程序员用不同模型形成**异源制衡**。
- **⚡ 并行规划团队** —— 规划器先产出模块依赖图与**接口契约**，再用 `asyncio.gather` 并发实现互不依赖的模块（实测约 2.3× 墙钟提速），契约机制防止接口漂移。
- **🧠 三层记忆（LangGraph checkpointer + store）** —— 会话记忆（按 thread 隔离）/ 工作记忆（跨模式维护的 TODO 进度线）/ 长期记忆（跨会话自动提取偏好与事实），含上下文压缩。
- **🔌 MCP 工具生态** —— 异步接入 `filesystem`（局部编辑 `edit_file`、代码搜索）与 `fetch`（网页读取）两个 MCP server。
- **🔒 沙箱权限** —— 文件操作限定目录；扩展 / 切换沙箱需人类 `y/n` 确认。
- **🎛 分角色模型** —— 不同角色（规划 / 写码 / 审查）按需匹配不同 LLM，配置外置，一处切换。
- **🔭 可观测性** —— 接入 Langfuse 链路追踪，记录每次 LLM 调用与工具执行的嵌套 trace、token 用量与会话分组。

---

## 🏗 架构

```mermaid
flowchart TD
    U([用户需求]) --> RT{路由判断}
    RT -->|简单单一| S[solo<br/>单 ReAct agent]
    RT -->|聚焦质量| W[workflow<br/>固定流程]
    RT -->|多模块项目| P[plan<br/>并行规划团队]

    subgraph TOOLS[共享能力]
      MCP[MCP 工具<br/>读写/局部编辑/搜索/看网页/跑命令]
      SB[沙箱权限层]
    end
    S --- TOOLS
    W --- TOOLS
    P --- TOOLS

    S --> RF[reflect<br/>更新 TODO + 提取长期记忆]
    W --> RF
    P --> RF
    RF --> MEM[(三层记忆<br/>会话 · 工作 · 长期)]
    MEM -.每轮注入.-> RT
```

整个一轮跑在顶层 LangGraph 状态图里：`compact → recall → route → (solo / workflow / plan) → reflect`。

---

## 🚀 快速开始

> 前置：Python 3.10、Node.js（filesystem MCP server 走 `npx`）、一个 OpenAI 兼容的 LLM 网关。

```bash
# 1. 虚拟环境
py -3.10 -m venv .venv

# 2. 安装依赖
.venv\Scripts\pip install -r requirements.txt

# 3. 配置模型（复制示例，填入你的网关地址与 key）
copy models.example.yaml models.yaml

# 4. 运行
.venv\Scripts\python auto_cli.py "写一个快速排序并测试"
```

进入后可持续多轮对话，输入 `exit` 退出。沙箱命令：`/cd <目录>` 切换、`/allow <路径>` 扩展、`/sandbox` 查看。

---

## 🧭 三种执行模式

| 模式 | 适用 | 怎么干 |
|------|------|--------|
| **solo** | 简单、单一、明确的任务 | 一个 ReAct agent 自己读写、跑命令、迭代 |
| **workflow** | 单核心交付物、要质量 | 固定流程：`review`（实现→独立审查→修复）/ `tdd`（先测试后实现）/ `debug`（实现→跑→修）/ `refactor`（读现有→重构→验证） |
| **plan** | 多模块项目，可拆分 | 规划器拆模块 + 定接口契约 → 程序员按依赖批次**并发**实现 |

---

## 🧠 三层记忆

| 层 | 存什么 | 机制 |
|----|--------|------|
| **会话记忆** | 本次会话的对话历史 | LangGraph `checkpointer`，按 `thread_id` 隔离；超长触发压缩（保留最近 + 结构化摘要） |
| **工作记忆** | 当前任务的 TODO（事项 / 状态 / 来源） | 所有模式经 `reflect` 节点统一维护，跨轮跨模式的进度主线 |
| **长期记忆** | 用户偏好 / 项目技术栈 / 约定 | LangGraph `store`，跨会话；`reflect` 自动提取、`recall` 每轮注入 |

> 当前默认 `InMemory` 后端（运行内有效），架构支持切换 SQLite 做跨重启持久化。

---

## 📁 项目结构

```
auto_cli.py            # ★ 主入口：路由 + MCP + 三层记忆 + 持续对话
config.py / models.yaml# 分角色模型配置（外置）
tracing.py             # Langfuse 链路追踪
agent/
  assistant.py         # 顶层记忆状态图（compact/recall/route/.../reflect）
  router.py            # 任务路由分类
  mcp_agent.py         # 异步 ReAct agent 引擎
  async_team.py        # 异步多 agent：程序员 / 审查员 / 并行规划团队
  planner.py           # 结构化规划（模块 + 依赖 + 接口契约）
  workflows.py         # 4 条固定工作流
  specialists.py       # 各角色提示词与专才
  sandbox.py           # 沙箱状态 + 申请改沙箱工具
  tools.py             # 原生工具（含沙箱越界拒绝）
  logger.py            # 交互日志（.log / .jsonl）
```

---

## ⚙️ 配置

所有模型、key、追踪设置都在 `models.yaml`（见 `models.example.yaml`）：

```yaml
gateway_url: https://your-gateway/v1
default_model: gpt-3.5-turbo
models:
  gpt-3.5-turbo: "sk-..."        # 每个模型一把独立 key
roles:                            # 角色 -> 模型，一处切换
  router: gpt-3.5-turbo
  planner: gpt-3.5-turbo
  coder: gpt-3.5-turbo
  reviewer: gpt-3.5-turbo
langfuse:                         # 可选，enabled: false 关闭
  enabled: false
```

---

## 🗺 路线图

- [ ] 上下文压缩实测与调优
- [ ] 长期记忆去重（语义相似度）
- [ ] checkpointer / store 切 SQLite 持久化
- [ ] 把 TODO 也注入 solo 上下文，让"跨模式共享"更彻底

---

## 📌 说明

这是一个**个人技术实践项目**，目标是从零跑通现代 LLM agent 的核心工程（路由、多 agent 编排、MCP、agent 记忆、可观测性），而非生产部署。

## 📄 License

[MIT](LICENSE)
