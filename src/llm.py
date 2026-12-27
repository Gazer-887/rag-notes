"""对话模型适配层（可替换实现）。

## ⚠️ 为什么不用 OpenAI 兼容端点（`/v1/chat/completions`）

实测 Ollama 0.34.0，三个问题叠加，**兼容层走不通**：

1. **不认 `num_ctx`** —— 通过 `extra_body={"num_ctx": 16384}` 传入会被静默忽略，
   `usage.total_tokens` 始终卡在 **4096**（显存 < 24 GiB 的默认档）
2. **不认 `think`** —— `extra_body={"think": False}` 无效，思考照常进行
3. 而 `qwen3.5` 是**思考模型** —— 思考过程会一路吃光输出预算，
   结果是 `finish_reason=length`、`message.content` **为空字符串**（一个字都没写）

## 实测对比（同一请求，`diary-26.09.09` 第 1 片）

| 配置 | 耗时 | done_reason | content | thinking |
|---|---|---|---|---|
| 兼容层 `num_ctx=16384` | 15.2s | `length` | **0** | 4549 |
| 兼容层 `+think=False` | 14.6s | `length` | **0** | 5052 |
| 原生 `num_ctx=16384` | **147.0s** | `length` | **0** | 51468 |
| **原生 `think=False` + `num_ctx=16384`** | **7.9s** | **`stop`** | **1696 字符有效 JSON** | 0 |

⇒ **必须走原生 `/api/chat`**：`options.num_ctx` 与 `think` 都可控。

> 注：兼容层的 `num_ctx` 失效是**静默**的 —— 不报错、不警告，只是数字不对。
> 若只看「请求成功」就收工，会得到「模型什么都没抽出来」的假结论。

用法：
    from llm import OllamaChat
    chat = OllamaChat()
    text = chat.chat("你是知识抽取器…", "【篇章】…")
"""
from __future__ import annotations

import httpx

DEFAULT_BASE_URL = "http://127.0.0.1:11434"
DEFAULT_MODEL = "qwen3.5:4b"    # 2026-10-02 升级：2B 抽取滥抽 20~30%(problem/004)，4B 逐字引用率显著更高
DEFAULT_NUM_CTX = 16384     # ⚠️ 显式设置；Ollama 按显存默认只给 4096
DEFAULT_TIMEOUT = 600.0


def ensure_service(base_url: str = DEFAULT_BASE_URL, timeout: float = 3.0) -> None:
    """探活 Ollama；不通就抛 `SystemExit` 并给出**可直接复制执行**的命令。

    ⚠️ Ollama 服务**不常驻**（进程随会话/终端结束而止）—— 实测每隔几小时
    开工就会撞上「连接被拒」。文案必须给出下一步动作，否则使用者只会看到
    一段 `httpx.ConnectError` 栈，**看不出是自己的服务没起**。
    """
    import sys

    try:
        httpx.get(f"{base_url.rstrip('/')}/api/version", timeout=timeout)
    except Exception as exc:  # noqa: BLE001 — 任何失败都视为「不通」
        print(f"⚠️ 连不上 Ollama（{base_url}）：{type(exc).__name__}", file=sys.stderr)
        print("   服务不常驻，先起它： ollama serve", file=sys.stderr)
        print("   若提示代理问题，加前缀清掉代理变量："
              " HTTP_PROXY= HTTPS_PROXY= NO_PROXY='*' ollama serve", file=sys.stderr)
        raise SystemExit(2)


class OllamaChat:
    """走 Ollama **原生** `/api/chat`。"""

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        base_url: str = DEFAULT_BASE_URL,
        num_ctx: int = DEFAULT_NUM_CTX,
        think: bool = False,          # ⚠️ 思考模型必须关，否则输出预算被思考吃光
        temperature: float = 0.1,
        timeout: float = DEFAULT_TIMEOUT,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.num_ctx = num_ctx
        self.think = think
        self.temperature = temperature
        self.timeout = timeout

    def chat(self, system: str, user: str) -> str:
        """返回助手消息正文（`content`）。思考内容（`thinking`）不计入。"""
        resp = httpx.post(
            f"{self.base_url}/api/chat",
            json={
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "stream": False,
                "think": self.think,
                "options": {"num_ctx": self.num_ctx, "temperature": self.temperature},
            },
            timeout=self.timeout,
        )
        resp.raise_for_status()
        data = resp.json()
        return (data.get("message") or {}).get("content") or ""

    def chat_raw(self, system: str, user: str) -> dict:
        """返回完整响应（调试用：看 done_reason / thinking 长度）。"""
        resp = httpx.post(
            f"{self.base_url}/api/chat",
            json={
                "model": self.model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                "stream": False,
                "think": self.think,
                "options": {"num_ctx": self.num_ctx, "temperature": self.temperature},
            },
            timeout=self.timeout,
        )
        resp.raise_for_status()
        return resp.json()
