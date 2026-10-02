"""检索层验收（FakeEmbedder，不依赖 Ollama，可离线跑）。

重点护三件事：
1. **引用格式能指回原文**（`source_file` → Obsidian 双链），且不靠 `date` 反推文件名
2. **知识层缺失时优雅降级** —— 双层架构的知识层是加速层，不是必需层
3. **query 侧必须走 `embed_query`**（拼 instruction 前缀）
"""
from retrieve import Hit, has_collection, search

import pytest


class FakeEmbedder:
    dim = 8

    def _vec(self, text: str):
        h = sum(ord(c) for c in text)
        return [float((h + i) % 97) / 97 for i in range(self.dim)]

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        self.last_query = text
        return self._vec(text)


class FakeCollection:
    """按 `where` 过滤的假 collection，返回预设结果。"""

    def __init__(self, rows: list[dict]):
        self.rows = rows
        self.last_kwargs: dict = {}

    def query(self, **kwargs):
        self.last_kwargs = kwargs
        rows = self.rows
        where = kwargs.get("where")
        if where:
            rows = [r for r in rows if all(r["meta"].get(k) == v for k, v in where.items())]
        k = kwargs.get("n_results", len(rows))
        rows = rows[:k]
        return {
            "ids": [[r["id"] for r in rows]],
            "documents": [[r["doc"] for r in rows]],
            "metadatas": [[r["meta"] for r in rows]],
            "distances": [[r.get("dist", 0.1) for r in rows]],
        }


def _rows():
    return [
        {
            "id": "h1",
            "doc": "内容一",
            "dist": 0.15,
            "meta": {
                "source_file": "diary-26.09.12.md",
                "heading_path": "2026-09-12 · 下半程 > 修「回滚失败」 > 二、为什么",
                "date": "2026-09-12",
                "source_project": "jiushililu",
            },
        },
        {
            "id": "h2",
            "doc": "内容二",
            "dist": 0.4,
            "meta": {
                # ⚠️ 跨日期那篇：date 与源文件日期不同 —— 这就是不能用 date 反推文件名的原因
                "source_file": "diary-26.09.12.md",
                "heading_path": "2026-09-13 · 凌晨 > 三、追加",
                "date": "2026-09-13",
                "source_project": "jiushililu",
            },
        },
        {
            "id": "h3",
            "doc": "内容三",
            "dist": 0.6,
            "meta": {
                "source_file": "diary-26.09.20.md",
                "heading_path": "2026-09-20 · 开发日记 > 二、CDP",
                "date": "2026-09-20",
                "source_project": "other",
            },
        },
    ]


# ------------------------------------------------------------------ 溯源引用

def test_cite_uses_obsidian_wikilink_and_strips_redundant_date_head():
    h = Hit(chunk_id="h1", text="t", score=0.9, meta=_rows()[0]["meta"])
    assert h.cite() == "[[diary-26.09.12]] › 修「回滚失败」 › 二、为什么"


def test_label_keeps_date_because_cross_date_files_need_it():
    """跨日期文件里 date ≠ 文件名日期 ⇒ 引用里必须带日期，否则分不清是哪个日子的块。"""
    h = Hit(chunk_id="h2", text="t", score=0.9, meta=_rows()[1]["meta"])
    assert "2026-09-13" in h.label()
    assert "diary-26.09.12" in h.label()      # 指回真正的源文件，而不是 date 反推的 09-13


def test_cite_survives_missing_metadata():
    """metadata 残缺时不能抛异常 —— 引用坏掉也要给出可读的降级文本。"""
    h = Hit(chunk_id="x", text="t", score=0.5, meta={})
    assert "未知来源" in h.cite()
    assert "文首" in h.trail


def test_trail_falls_back_when_heading_path_empty():
    h = Hit(chunk_id="x", text="t", score=0.5,
            meta={"source_file": "a.md", "heading_path": "2026-09-09 · 立项日"})
    assert h.trail == "（文首）"               # 去掉日期章名后就没了 → 降级


# ------------------------------------------------------------------ 检索

def test_search_returns_hits_sorted_by_similarity():
    hits = search(FakeCollection(_rows()), FakeEmbedder(), "回滚为什么失败", k=3)
    assert [h.chunk_id for h in hits] == ["h1", "h2", "h3"]
    assert hits[0].score == pytest.approx(0.85)      # 余弦距离 0.15 → 相似度 0.85


def test_search_uses_embed_query_not_embed_documents():
    """⚠️ query 侧必须拼 instruction 前缀，否则召回变差（embed.py 的设计前提）。"""
    emb = FakeEmbedder()
    search(FakeCollection(_rows()), emb, "为什么")
    assert emb.last_query == "为什么"


def test_search_passes_where_filter_to_collection():
    col = FakeCollection(_rows())
    hits = search(col, FakeEmbedder(), "x", k=3, where={"source_project": "jiushililu"})
    assert col.last_kwargs["where"] == {"source_project": "jiushililu"}
    assert all(h.meta["source_project"] == "jiushililu" for h in hits)
    assert len(hits) == 2


# ------------------------------------------------------------ 双层优雅降级

class FakeClient:
    def __init__(self, names):
        self.names = names

    def list_collections(self):
        return [type("C", (), {"name": n})() for n in self.names]

    def get_collection(self, name):
        return FakeCollection(_rows())


def test_kb_layer_absent_is_not_an_error():
    """知识层未建时返回 False —— 由调用方降级到原文层，而不是抛异常。"""
    assert has_collection(FakeClient(["source_chunks"]), "kb_entries") is False
    assert has_collection(FakeClient(["source_chunks", "kb_entries"]), "kb_entries") is True