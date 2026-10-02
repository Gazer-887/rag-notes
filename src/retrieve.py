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
    def is_kb(self) -> bool:
        """知识层条目（`doc_type == kb_entry`）。"""
        return self.meta.get("doc_type") == "kb_entry"

    @property
    def origin_file(self) -> str:
        """**原文**文件名。知识层条目在另一个 vault，条目文件名不是原文位置。"""
        return self.meta.get("src_file") or self.source_file

    @property
    def trail(self) -> str:
        """可读的章节路径（去掉与文件名重复的首段日期）。"""
        parts = [p for p in (self.meta.get("heading_path") or "").split(" > ") if p.strip()]
        if parts and _DATE_HEAD.match(parts[0]):
            parts = parts[1:]
        return " › ".join(parts) if parts else "（文首）"

    def cite(self) -> str:
        """Obsidian 双链式引用。

        知识层条目是**另一个 vault 的文件**，双链过去看不到原文 ——
        所以知识层引用给「条目名 + 原文出处」两段，让用户知道去哪核对。
        """
        if self.is_kb:
            entry = Path(self.source_file).stem if self.source_file else "未知条目"
            origin = Path(self.origin_file).stem if self.origin_file else "?"
            return f"知识条目《{entry}》→ 原文 [[{origin}]] › {self.trail}"
        stem = Path(self.source_file).stem if self.source_file else "未知来源"
        return f"[[{stem}]] › {self.trail}"

    def label(self) -> str:
        """带日期的引用行（跨日期的那篇靠日期区分同日块）。"""
        d = self.meta.get("date") or ""
        src = self.origin_file or self.source_file
        return f"[[{Path(src).stem if src else '?'}]] · {d} › {self.trail}"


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


def find_pinned(collection, keyword: str, *, where: dict | None = None) -> list[Hit]:
    """捞「常驻材料」：heading_path 含 `keyword` 的块。

    ## 为什么需要它（2026-10-02 实测）

    `DIARY/术语词典.md` 里有几个选型已被 `decisions/002` 修订（原样答会给出
    过时事实）。修订说明写成了文件里的独立章节 —— **实测召不回来**：
    问「什么是RAG」时 top-5 全是 RAG 定义本身，相似度 0.72~0.81，
    而那张修订表只有 0.4 上下，**永远进不了 top-k**。

    ⇒ 结论：**只放在独立章节里的修订信息等于不存在** —— 它得先被检索到才起作用，
    而它存在的意义恰恰是纠正那些**被检索到**的内容。
    唯一可靠做法：把它当**常驻材料**，无条件放在材料最前。
    """
    got = collection.get(where=where or None, include=["documents", "metadatas"])
    hits: list[Hit] = []
    for cid, doc, meta in zip(got["ids"], got["documents"], got["metadatas"]):
        meta = dict(meta or {})
        if keyword in (meta.get("heading_path") or ""):
            hits.append(Hit(chunk_id=cid, text=doc or "", meta=meta, score=1.0))
    return hits


def search_fused(
    client,
    embedder,
    query: str,
    *,
    k: int = DEFAULT_K,
    k_kb: int = 6,
    kb_name: str = "kb_entries",
    where: dict | None = None,
) -> list[Hit]:
    """**融合检索**（双层唯一正确的用法）：两层候选合并后按相似度统一重排。

    ## ⚠️ 为什么不能分层拼接（2026-10-02 实测踩坑）

    最初实现是「知识层 top-3 + 原文层 top-5」**直接拼接**，知识层硬占前排。
    实测**指标断崖式下降**：

    | 配置 | 文件级 top-1 | top-3 |
    |---|---:|---:|
    | 纯原文层 | 80.0% | 96.0% |
    | 分层拼接（错） | **40.0%** | **64.0%** |

    根因：知识层条目是**原文的子集且更短**，相似度天然低于完整段落；
    分层拼接等于**强行让最弱的候选占住最好的位置**。
    ⇒ 两层只能在**同一排序空间**里竞争（融合重排），不能分层。
    """
    hits: list[Hit] = []
    if has_collection(client, kb_name):
        hits += search(client.get_collection(kb_name), embedder, query, k=k_kb, where=where)
    hits += search(client.get_collection("source_chunks"), embedder, query, k=max(k, k_kb), where=where)
    hits.sort(key=lambda h: -h.score)
    return hits[:k]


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