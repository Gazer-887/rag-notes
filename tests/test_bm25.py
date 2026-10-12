"""BM25 与混合检索验收（全离线，Fake 设施，不依赖 Ollama）。

重点护四件事：
1. 中文 bigram 分词行为（中英混排是本草稿语料的特征）
2. BM25 打分行为：词频高的排前、罕见词压过常见词
3. **BM25 独有命中能进融合结果** —— 向量路排不上的文档靠关键词捞回来，
   这是混合检索的全部意义（缩写/技术名词精确匹配）
4. where 过滤**同时作用于两路**（口径不一致会让别的项目的块混进来）
"""
import pytest

from bm25 import BM25Index, tokenize
from retrieve import Hit, HybridRetriever, has_collection


# ------------------------------------------------------------------ 分词

def test_tokenize_chinese_bigram():
    assert tokenize("假绿灯") == ["假绿", "绿灯"]


def test_tokenize_english_keeps_whole_word():
    """字段名不能切碎：`auth` 是一个词，不是 `au`/`th`。"""
    assert tokenize("Electron CDP") == ["electron", "cdp"]


def test_tokenize_mixed_zh_en():
    assert tokenize("用 CDP 模拟") == ["用", "cdp", "模拟"]


def test_tokenize_drops_punctuation():
    """标点把中文段断开 —— 「回滚」「失败」各自成段，不会跨标点连读。"""
    assert tokenize("回滚，失败！") == ["回滚", "失败"]


def test_tokenize_empty_and_none_safe():
    assert tokenize("") == []
    assert tokenize(None) == []


# ------------------------------------------------------------------ BM25 打分

def _idx():
    return BM25Index().build(
        ["a", "b", "c"],
        [
            "回滚失败的回滚回滚根因根因根因",      # 查询词出现多次
            "菜单在按下鼠标那一刻把自己关掉了",
            "回滚一次，与根因无关的段落",
        ],
    )


def test_bm25_ranks_term_frequency_first():
    hits = _idx().search("回滚根因", k=3)
    assert hits[0][0] == "a"                      # 词频最高的排第一
    assert all(s > 0 for _, s in hits)


def test_bm25_rare_term_beats_common_term():
    """罕见词权重压过常见词：词「鼠标」只在 b 出现，查询它必须命中 b。"""
    got = _idx().search("鼠标", k=3)
    assert [cid for cid, _ in got] == ["b"]
    idx = _idx()
    assert idx._idf("鼠标") > idx._idf("回滚")    # 文档频率低的 idf 更高


def test_bm25_query_terms_deduplicated():
    """查询词重复不双倍计分（query 侧 set 去重）。"""
    idx = _idx()
    assert idx.search("回滚 回滚 回滚", k=3) == idx.search("回滚", k=3)


def test_bm25_empty_query_and_empty_index_safe():
    assert _idx().search("", k=3) == []
    assert BM25Index().search("回滚", k=3) == []


def test_bm25_absent_query_term_returns_empty():
    """查询词完全不在语料 ⇒ 无命中（不会拿 idf 爆炸制造假高分）。"""
    assert _idx().search("量子纠缠", k=3) == []


# ------------------------------------------------------------------ Fake 设施

class FakeCol:
    """带 `query`（按 dist 升序）与 `get`（全量/where）的假 collection。"""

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


def _src_rows():
    return [
        {"id": "s1", "doc": "布局设计与三轮迭代", "dist": 0.10,
         "meta": {"source_file": "diary-26.09.12.md", "source_project": "example"}},
        {"id": "s2", "doc": "会话存储分层方案", "dist": 0.20,
         "meta": {"source_file": "diary-26.09.12.md", "source_project": "example"}},
        {"id": "s3", "doc": "回滚失败的根因是菜单自己关掉了", "dist": 0.90,
         "meta": {"source_file": "diary-26.09.12.md", "source_project": "example"}},
    ]


class FakeClient:
    def __init__(self, names):
        self.names = names

    def list_collections(self):
        return [type("C", (), {"name": n})() for n in self.names]

    def get_collection(self, name):
        return FakeCol(_src_rows())


# ------------------------------------------------------------------ 混合检索

def test_bm25_only_hit_enters_fused_results():
    """⭐ 混合检索的存在意义：s3 向量路排第三（dist 0.9 几乎垫底），
    但字面含「回滚」「根因」⇒ BM25 路把它捞进融合锅。

    若只有向量路，pool=2 时它连候选都进不来。
    """
    r = HybridRetriever(FakeClient(["source_chunks"]), FakeEmb(), pool=2)
    hits = r.search("回滚失败的根因", k=3)
    ids = [h.chunk_id for h in hits]
    assert "s3" in ids


def test_two_way_agree_ranks_first():
    """两路都排某文档靠前 ⇒ RRF 分数累加，它必须排第一。

    s1 向量 rank1 + BM25 rank1（「布局」只在它文中）⇒ 第一。
    """
    r = HybridRetriever(FakeClient(["source_chunks"]), FakeEmb())
    hits = r.search("布局设计", k=3)
    assert hits[0].chunk_id == "s1"
    # 融合分必须单调不增
    scores = [round(h.score, 6) for h in hits]
    assert scores == sorted(scores, reverse=True)


def test_where_filter_applies_to_both_paths():
    """where 必须同时约束向量路与 BM25 路 —— 否则 BM25 会把
    已过滤掉的项目的块排上来（口径不一致 = 静默漏数据）。"""
    rows = _src_rows() + [
        {"id": "x1", "doc": "回滚根因，另一个项目", "dist": 0.05,
         "meta": {"source_file": "other.md", "source_project": "other"}},
    ]
    client = FakeClient(["source_chunks"])
    client.get_collection = lambda name: FakeCol(rows)
    r = HybridRetriever(client, FakeEmb())
    hits = r.search("回滚根因", k=5, where={"source_project": "example"})
    assert all(h.meta["source_project"] == "example" for h in hits)
    assert "x1" not in [h.chunk_id for h in hits]


def test_k_respects_truncation():
    r = HybridRetriever(FakeClient(["source_chunks"]), FakeEmb())
    assert len(r.search("回滚", k=2)) == 2


def test_kb_layer_absent_degrades_gracefully():
    """知识层未建 ⇒ 少两路，不报错（双层架构的 graceful 降级）。"""
    client = FakeClient(["source_chunks"])
    assert has_collection(client, "kb_entries") is False
    hits = HybridRetriever(client, FakeEmb()).search("回滚", k=3)
    assert hits and all(not h.is_kb for h in hits)


def test_index_is_cached_across_queries():
    """多轮复用：BM25 索引只建一次（key = 层 + where）。"""
    r = HybridRetriever(FakeClient(["source_chunks"]), FakeEmb())
    r.search("回滚", k=3)
    n = len(r._cache)
    r.search("布局", k=3)
    assert len(r._cache) == n == 1


def test_empty_query_does_not_crash():
    """空查询不炸即可（CLI 层已挡空输入；向量路对空串仍有向量，返回什么不强求）。"""
    r = HybridRetriever(FakeClient(["source_chunks"]), FakeEmb())
    assert isinstance(r.search("", k=3), list)
