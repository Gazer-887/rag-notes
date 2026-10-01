"""embedding 适配层（可替换实现）。

设计依据 `NOTEBOOK/decisions/002` §四：

* 第一批走 Ollama 的 **OpenAI 兼容端点**；本层做成**可替换接口**，
  保留将来脱离 Ollama 直接加载模型的可能（届时换一个 Embedder 实现即可）
* **query 侧自拼 instruction 前缀，passage 侧不拼** —— Ollama 的 `/api/embed`
  与 `/v1/embeddings` 都没有 instruction 参数，必须由代码自行拼接
* 这是放弃 bge-m3 之后应当拿回的收益（千问支持指令调优），不用等于白选千问

用法：
    from embed import OllamaEmbedder
    emb = OllamaEmbedder()
    vecs = emb.embed_documents(["正文一", "正文二"])   # 不拼前缀
    q = emb.embed_query("假绿灯是什么意思？")           # 拼前缀
"""
from __future__ import annotations

from typing import Protocol, Sequence

DEFAULT_QUERY_INSTRUCTION = "为检索中文技术笔记生成向量："


class Embedder(Protocol):
    """可替换的 embedding 接口。"""

    dim: int

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """passage 侧：**不拼** instruction 前缀。"""
        ...

    def embed_query(self, text: str) -> list[float]:
        """query 侧：**拼** instruction 前缀。"""
        ...


class OllamaEmbedder:
    """走 Ollama 的 OpenAI 兼容端点（`/v1/embeddings`）。"""

    def __init__(
        self,
        model: str = "qwen3-embedding:0.6b",
        base_url: str = "http://127.0.0.1:11434/v1",
        query_instruction: str = DEFAULT_QUERY_INSTRUCTION,
        dim: int = 1024,
        batch_size: int = 32,
    ) -> None:
        from openai import OpenAI

        self.model = model
        self.dim = dim
        self.query_instruction = query_instruction
        self.batch_size = batch_size
        # 本地服务，api_key 仅占位（OpenAI SDK 要求非空）
        self._client = OpenAI(base_url=base_url, api_key="ollama")

    def _embed(self, texts: Sequence[str]) -> list[list[float]]:
        out: list[list[float]] = []
        items = list(texts)
        for i in range(0, len(items), self.batch_size):
            batch = items[i : i + self.batch_size]
            resp = self._client.embeddings.create(model=self.model, input=batch)
            out.extend(d.embedding for d in resp.data)
        return out

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return self._embed(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._embed([f"{self.query_instruction}{text}"])[0]
