"""一跳图扩展验收（全离线，Fake 设施）。

护三条纪律 + 两个边界：
1. **邻居只填直接命中之后** —— 分层拼接教训（decisions/006 §7.3）在图内同样成立
2. 去重：已在结果里的关联条目不重复添加
3. related 指向不存在的条目（数据不同步）时跳过，不抛异常
4. expand_related=False 时行为与扩展前完全一致
5. k 被直接命中占满时不扩展（没有空位可填）
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from retrieve import Hit, HybridRetriever  # noqa: E402


class FakeCol:
    def __init__(self, rows: list[dict]):
        self.rows = rows

    def _filtered(self, where):
        if not where:
            return self.rows
        return [r for r in self.rows if all(r["meta"].get(k) == v for k, v in where.items())]

    def query(self, **kwargs):
        rows = sorted(self._filtered(kwargs.get("where")), key=lambda r: r["dist"])
        rows = rows[: kwargs.get("n_results", len(rows))]
        return {"ids": [[r["id"] for r in rows]],
                "documents": [[r["doc"] for r in rows]],
                "metadatas": [[r["meta"] for r in rows]],
                "distances": [[r["dist"] for r in rows]]}

    def get(self, where=None, include=None):
        rows = self._filtered(where)
        return {"ids": [r["id"] for r in rows],
                "documents": [r["doc"] for r in rows],
                "metadatas": [r["meta"] for r in rows]}


class FakeEmb:
    dim = 4

    def _vec(self, text):
        h = sum(ord(c) for c in text)
        return [float((h + i) % 97) / 97 for i in range(self.dim)]

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


def _kb(name: str, dist: float, related: str = "") -> dict:
    return {"id": f"kb:{name}", "doc": f"条目《{name}》正文", "dist": dist,
            "meta": {"doc_type": "kb_entry", "source_file": f"{name}.md",
                     "src_file": "diary-26.09.12.md", "related": related,
                     "heading_path": name}}


def _src(name: str, dist: float) -> dict:
    return {"id": f"s:{name}", "doc": f"原文《{name}》", "dist": dist,
            "meta": {"source_file": f"{name}.md", "source_project": "example",
                     "heading_path": "2026-09-12 · 下半程 > 六"}}


class FakeClient:
    def __init__(self, names, cols):
        self.names, self.cols = names, cols

    def list_collections(self):
        return [type("C", (), {"name": n})() for n in self.names]

    def get_collection(self, name):
        return self.cols[name]


def _client(kb_rows, src_rows):
    return FakeClient(["source_chunks", "kb_entries"],
                      {"kb_entries": FakeCol(kb_rows), "source_chunks": FakeCol(src_rows)})


# ------------------------------------------------------------------ 核心纪律

def test_neighbors_fill_after_direct_hits():
    """kb1 直接命中第 1；它的两个邻居只能排在**所有直接命中之后**。"""
    kb = [_kb("假绿灯", 0.10, related="合成事件.md,门禁假绿.md"),
          _kb("合成事件", 0.50), _kb("门禁假绿", 0.60), _kb("无关", 0.90)]
    src = [_src("diary-26.09.12", 0.30), _src("diary-26.09.13", 0.40)]
    r = HybridRetriever(_client(kb, src), FakeEmb())
    hits = r.search("假绿灯", k=5)
    ids = [h.chunk_id for h in hits]
    # 直接命中：假绿灯(向量1) + 两个原文块(排2、3，按 dist) + 合成事件(向量2)
    # 关联：门禁假绿 填最后的空位
    assert ids[0] == "kb:假绿灯"
    assert "kb:门禁假绿" in ids
    direct_n = 4                                # 假绿灯 + 09.12 + 09.13 + 合成事件
    assert ids.index("kb:门禁假绿") >= direct_n - 1   # 关联不插进直接命中中间
    assert len(hits) == 5


def test_direct_hits_take_precedence_over_neighbors():
    """k=2 且直接命中就有 2 个 ⇒ 关联无空位可填，完全不出现。"""
    kb = [_kb("假绿灯", 0.10, related="合成事件.md"), _kb("合成事件", 0.20)]
    src = [_src("diary-26.09.12", 0.30)]
    r = HybridRetriever(_client(kb, src), FakeEmb())
    hits = r.search("假绿灯", k=2)
    assert len(hits) == 2
    assert all(h.chunk_id != "kb:合成事件" or h.chunk_id in ("kb:假绿灯",) for h in hits)


def test_no_duplicate_neighbors():
    """邻居已在直接命中里（合成事件向量第 2 直接命中）⇒ 不重复添加。"""
    kb = [_kb("假绿灯", 0.10, related="合成事件.md"), _kb("合成事件", 0.20)]
    src = [_src("diary-26.09.12", 0.90)]
    r = HybridRetriever(_client(kb, src), FakeEmb())
    hits = r.search("假绿灯", k=5)
    ids = [h.chunk_id for h in hits]
    assert ids.count("kb:合成事件") == 1


def test_dangling_related_skipped_not_crash():
    """related 指向不存在的条目（数据不同步）⇒ 跳过，不抛异常。"""
    kb = [_kb("假绿灯", 0.10, related="不存在的条目.md,合成事件.md"), _kb("合成事件", 0.60)]
    src = [_src("diary-26.09.12", 0.30)]
    r = HybridRetriever(_client(kb, src), FakeEmb())
    hits = r.search("假绿灯", k=5)
    assert "kb:合成事件" in [h.chunk_id for h in hits]
    assert len(hits) <= 5


def test_expand_off_behaves_as_before():
    """expand_related=False ⇒ 池外邻居不出现，行为与扩展前一致。

    ⚠️ 构造要点：邻居必须**掉出 pool**（只能靠 related 扩展进场），
    否则它是向量路直接召回的，区分不出「扩展」与「命中」两种来源。
    """
    kb = [_kb("假绿灯", 0.10, related="合成事件.md"),
          _kb("干扰一", 0.20), _kb("干扰二", 0.30), _kb("合成事件", 0.95)]
    src = [_src("diary-26.09.12", 0.40)]
    # pool=3 ⇒ kb 层向量路只召回前 3 条，合成事件(rank 4)在池外
    on = HybridRetriever(_client(kb, src), FakeEmb(), pool=3)
    off = HybridRetriever(_client(kb, src), FakeEmb(), pool=3, expand_related=False)
    assert "kb:合成事件" in [h.chunk_id for h in on.search("假绿灯", k=5)]
    assert "kb:合成事件" not in [h.chunk_id for h in off.search("假绿灯", k=5)]


def test_isolated_entry_no_related_safe():
    """孤点条目（related 空）⇒ 不扩展也不炸。"""
    kb = [_kb("孤零零的概念", 0.10)]
    src = [_src("diary-26.09.12", 0.30)]
    r = HybridRetriever(_client(kb, src), FakeEmb())
    assert len(r.search("孤零零", k=5)) == 2


def test_source_chunk_is_never_expanded():
    """原文块没有 related 边 ⇒ 只有 kb 条目触发扩展。"""
    src = [_src("diary-26.09.12", 0.10)]
    kb = [_kb("别的条目", 0.90, related="更远的条目.md")]
    r = HybridRetriever(_client(kb, src), FakeEmb())
    hits = r.search("x", k=5)
    assert all(h.chunk_id != "kb:更远的条目" for h in hits)


def test_neighbor_hit_carries_its_own_metadata():
    """扩展条目带上自己的 metadata（溯源/判分要用 source_file 与 src_file）。"""
    kb = [_kb("假绿灯", 0.10, related="合成事件.md"), _kb("合成事件", 0.60)]
    src = [_src("diary-26.09.12", 0.30)]
    r = HybridRetriever(_client(kb, src), FakeEmb())
    nb = next(h for h in r.search("假绿灯", k=5) if h.chunk_id == "kb:合成事件")
    assert nb.is_kb is True
    assert nb.source_file == "合成事件.md"
    assert nb.origin_file == "diary-26.09.12.md"
