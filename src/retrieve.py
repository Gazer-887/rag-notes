"""检索层：问题 → top-k 原文块 → 带溯源引用的上下文。

## 为什么引用格式这么设计

答案里每条结论都要能**一眼核对回原文** —— 这是双层架构（`decisions/005`）的
核心承诺。格式取 Obsidian 双链：直接在 vault 里点开。

    [1] 来源：[[diary-26.09.12]] › 一、今天我到底问了什么 › Q1 · 我想做个 Agent 应用

`heading_path` 首段是日期章名（`2026-09-12 · …`），与文件名重复，去掉更短。
⚠️ **不能靠 `date` 字段反推文件名**：实测 `diary-26.09.12` 含 09-12 与 09-13
两个日期，反推会把 09-13 的块指到不存在的 `diary-26.09.13`。
**指错的引用比没有引用更坏** —— 用户点进去发现没有，还以为自己记错了。
⇒ 溯源字段只能是 `source_file`。

## 双层的 graceful 降级

知识层（`kb_entries`）是**可选加速层**，还没建时本模块照常工作 —— 只检索原文层。
用 `has_collection()` 判存在，而不是让调用方处理异常。

用法：
    from index import open_collection
    from retrieve import search

    col = open_collection("data/chroma")
    hits = search(col, embedder, "为什么不能事后补偿？", k=5)
    for h in hits:
        print(h.cite(), h.text[:40])
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import chromadb

_DATE_HEAD = re.compile(r"^\d{4}-\d{2}-\d{2}")
DEFAULT_K = 5


@dataclass
class Hit:
    """一条检索命中。`score` 越大越相似（Chroma 返回的是余弦距离，已转换）。"""

    chunk_id: str
    text: str
    meta: dict
    score: float

    @property
    def source_file(self) -> str:
        return self.meta.get("source_file") or ""

    @property
    def trail(self) -> str:
        """可读的章节路径（去掉与文件名重复的首段日期）。"""
        parts = [p for p in (self.meta.get("heading_path") or "").split(" > ") if p.strip()]
        if parts and _DATE_HEAD.match(parts[0]):
            parts = parts[1:]
        return " › ".join(parts) if parts else "（文首）"

    def cite(self) -> str:
        """Obsidian 双链式引用。"""
        stem = Path(self.source_file).stem if self.source_file else "未知来源"
        return f"[[{stem}]] › {self.trail}"

    def label(self) -> str:
        """带日期的引用行（跨日期的那篇靠日期区分同日块）。"""
        d = self.meta.get("date") or ""
        return f"[[{Path(self.source_file).stem if self.source_file else '?'}]] · {d} › {self.trail}"


def has_collection(client, name: str) -> bool:
    """知识层是否已建。未建时检索照常降级到原文层。"""
    try:
        return any(c.name == name for c in client.list_collections())
    except Exception:
        return False


def search(
    collection,
    embedder,
    query: str,
    k: int = DEFAULT_K,
    where: dict | None = None,
) -> list[Hit]:
    """单层检索：返回按相似度降序的 top-k。

    `where` 走 Chroma 原生过滤（如 `{"source_project": "jiushililu"}`）。
    ⚠️ query 侧必须用 `embed_query`（拼 instruction 前缀），不能复用 passage 侧 ——
    否则召回会明显变差，见 `embed.py` 的设计说明。
    """
    got = collection.query(
        query_embeddings=[embedder.embed_query(query)],
        n_results=k,
        where=where or None,
        include=["documents", "metadatas", "distances"],
    )
    docs = (got.get("documents") or [[]])[0]
    metas = (got.get("metadatas") or [[]])[0]
    dists = (got.get("distances") or [[]])[0]
    ids = (got.get("ids") or [[]])[0]

    out: list[Hit] = []
    for cid, doc, meta, dist in zip(ids, docs, metas, dists):
        out.append(
            Hit(
                chunk_id=cid,
                text=doc or "",
                meta=dict(meta or {}),
                score=1.0 - float(dist),      # 余弦距离 → 相似度（越大越像）
            )
        )
    return out


def search_two_layer(
    client,
    embedder,
    query: str,
    *,
    k_source: int = DEFAULT_K,
    k_kb: int = 3,
    kb_name: str = "kb_entries",
    where: dict | None = None,
) -> tuple[list[Hit], list[Hit]]:
    """双层检索：知识层（若有）+ 原文层。

    返回 `(kb_hits, source_hits)`。
    知识层是**加速层不是必需层** —— 未建时返回空列表，问答仍走原文层。
    """
    kb_hits: list[Hit] = []
    if has_collection(client, kb_name):
        kb = client.get_collection(kb_name)
        kb_hits = search(kb, embedder, query, k=k_kb, where=where)

    src = client.get_collection("source_chunks")
    return kb_hits, search(src, embedder, query, k=k_source, where=where)