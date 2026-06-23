"""
config.py —— 模型配置入口

实际的模型、key、角色映射都放在 models.yaml 里（改那个文件即可，无需动代码）。
本文件负责读取 yaml 并提供 get_llm(role=...)。
"""

from pathlib import Path

import yaml
from langchain_openai import ChatOpenAI

import tracing

_CONFIG_PATH = Path(__file__).parent / "models.yaml"


def _load():
    if not _CONFIG_PATH.exists():
        raise FileNotFoundError(f"找不到配置文件 {_CONFIG_PATH}，请创建 models.yaml")
    with open(_CONFIG_PATH, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not cfg or "models" not in cfg:
        raise ValueError("models.yaml 格式错误：至少要有 models 段")
    return cfg


_cfg = _load()
API_URL = _cfg["gateway_url"]
MODELS = _cfg["models"]                                  # 模型名 -> key
ROLE_MODELS = _cfg.get("roles", {})                      # 角色 -> 模型名
DEFAULT_MODEL = _cfg.get("default_model") or next(iter(MODELS))

# 启动时初始化 Langfuse 追踪（按 models.yaml 的 langfuse 段；未配/关闭则空操作）
TRACING_ON = tracing.init(_cfg.get("langfuse"))


def get_llm(temperature: float = 0, role: str = None, **kwargs) -> ChatOpenAI:
    """按 role 选模型及其 key 返回 Chat 模型；自动挂上 Langfuse 回调（若启用）。

    role 没配、或配的模型不在 models 里，都回退到 default_model。
    """
    model = ROLE_MODELS.get(role, DEFAULT_MODEL)
    if model not in MODELS:
        model = DEFAULT_MODEL
    cbs = tracing.callbacks() + (kwargs.pop("callbacks", None) or [])
    return ChatOpenAI(
        model=model,
        temperature=temperature,
        api_key=MODELS[model],
        base_url=API_URL,
        callbacks=cbs or None,
        **kwargs,
    )


if __name__ == "__main__":
    # 直接运行可检查配置是否加载正常、各角色用什么模型
    import io
    import sys
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
    print(f"网关: {API_URL}")
    print(f"默认模型: {DEFAULT_MODEL}")
    print("角色 -> 模型:")
    for r, m in ROLE_MODELS.items():
        ok = "" if m in MODELS else "  ⚠ 不在 models 里，将回退默认"
        print(f"  {r:9} -> {m}{ok}")
