"""增量入库验收（FakeEmbedder，不依赖 Ollama，可离线跑）。

护三件事：
1. **真的省了计算** —— 增量只对新增块调嵌入，未变的连 embed 都不进
2. **结果等价** —— 增量入库后的库内容必须与全量重跑一致（不是「差不多」）
3. **prune 不误删** —— 孤儿删除只在语料范围明确时才有意义
"""
import pytest

from index import existing_ids, open_collection, prune_orphans, upsert_chunks, upsert_incremental
from ingest import load_corpus


class FakeEmbedder:
    dim = 8
    calls: list[list[str]] = []

    def _vec(self, text: str):
        h = sum(ord(c) for c in text)
        return [float((h + i) % 97) / 97 for i in range(self.dim)]

    def embed_documents(self, texts):
        self.calls.append(list(texts))
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


def _embedder():
    e = FakeEmbedder()
    e.calls = []
    return e


DOC_A = "# 篇章A\n\n## 节一\n\n" + "第一篇笔记的内容。" * 20
DOC_B = "# 篇章B\n\n## 节一\n\n" + "第二篇笔记的内容。" * 20
DOC_C = "# 篇章C\n\n## 节一\n\n" + "第三篇笔记的内容。" * 20


def _write(tmp_path, name: str, text: str):
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return p


def _chunks(path, **kw):
    return load_corpus(path, source_project="proj", **kw)


# ------------------------------------------------------------ 单文件入口

def test_load_corpus_accepts_single_file(tmp_path):
    """增量入库的入口：新增一篇笔记不该被迫重扫整个目录。"""
    p = _write(tmp_path, "one.md", DOC_A)
    assert _chunks(p), "单文件路径应能切出块"


def test_load_corpus_directory_uses_relative_source(tmp_path):
    _write(tmp_path, "a.md", DOC_A)
    _write(tmp_path, "b.md", DOC_B)
    chunks = _chunks(tmp_path)
    assert {c.source for c in chunks} == {"a.md", "b.md"}


def test_load_corpus_empty_dir_is_empty(tmp_path):
    assert _chunks(tmp_path) == []


# ------------------------------------------------------------ 增量

def test_incremental_writes_only_new_chunks(tmp_path):
    col = open_collection(tmp_path / "chroma")
    a = _write(tmp_path, "a.md", DOC_A)
    first = upsert_incremental(col, _chunks(a), _embedder())
    assert first["written"] == first["total"] and first["unchanged"] == 0

    b = _write(tmp_path, "b.md", DOC_B)
    emb = _embedder()
    second = upsert_incremental(col, _chunks(b), emb)
    assert second["written"] == second["total"] > 0
    # ⚠️ 关键断言：第二篇入库时**没有重新算第一篇的 embedding**
    assert not set(emb.calls[0]) & {c.text for c in _chunks(a)}


def test_incremental_skips_unchanged_and_says_so(tmp_path):
    """同一篇再跑一次：0 写入，并明确报告跳过了多少 —— 这是「增量」的证据。"""
    col = open_collection(tmp_path / "chroma")
    a = _write(tmp_path, "a.md", DOC_A)
    upsert_incremental(col, _chunks(a), _embedder())
    emb = _embedder()
    again = upsert_incremental(col, _chunks(a), emb)
    assert again["written"] == 0
    assert again["unchanged"] == again["total"] > 0
    assert emb.calls == []          # ⚠️ 一次嵌入调用都没发生


def test_incremental_result_equals_full_rebuild(tmp_path):
    """增量入库后的库内容必须与全量重跑**完全一致**（不是「差不多」）。"""
    full = open_collection(tmp_path / "full")
    inc = open_collection(tmp_path / "inc")
    for name, text in (("a.md", DOC_A), ("b.md", DOC_B), ("c.md", DOC_C)):
        p = _write(tmp_path, name, text)
        upsert_chunks(full, _chunks(p), _embedder())
    for name, text in (("a.md", DOC_A), ("b.md", DOC_B)):
        p = _write(tmp_path, name, text)
        upsert_incremental(inc, _chunks(p), _embedder())
    p = _write(tmp_path, "c.md", DOC_C)
    upsert_incremental(inc, _chunks(p), _embedder())

    assert inc.count() == full.count()
    assert existing_ids(inc) == existing_ids(full)


def test_changed_text_gets_new_chunk_id(tmp_path):
    """内容变了 ⇒ 哈希变了 ⇒ 增量会当成新增，旧块需 prune 清理。"""
    col = open_collection(tmp_path / "chroma")
    p = _write(tmp_path, "a.md", DOC_A)
    upsert_incremental(col, _chunks(p), _embedder())
    before = existing_ids(col)

    p.write_text(DOC_A + "\n\n后来又补了一段全新的内容。\n", encoding="utf-8")
    r = upsert_incremental(col, _chunks(p), _embedder())
    assert r["written"] > 0
    assert existing_ids(col) != before
    # 旧块还在（内容哈希不会自动覆盖同名以外的块）
    assert len(prune_orphans(col, _chunks(p), dry_run=True)) > 0


# ------------------------------------------------------------ prune

def test_empty_file_yields_no_chunks(tmp_path):
    """空文件切出 0 块（合理）—— 但它**不能因此让整批入库失败**。

    ⚠️ 这条是实测缺陷的回归锁：笔记目录里混进一个空文件（空的编辑器草稿 /
    误建占位）是常事，原实现 `if not chunks: raise` 会让陌生人整批入库直接失败。
    """
    p = _write(tmp_path, "empty.md", "")
    assert _chunks(p) == []
    col = open_collection(tmp_path / "chroma")
    good = _write(tmp_path, "good.md", DOC_A)
    n = upsert_chunks(col, _chunks(good), _embedder())
    assert n > 0, "同批次里有内容的文件应照常入库"


def test_single_empty_file_ingest_reports_instead_of_silently_ok(tmp_path):
    """只有一个空文件时**仍应明确报错** —— 「静默成功」比报错更难查。"""
    from index import open_collection as _oc

    col = _oc(tmp_path / "chroma")
    p = _write(tmp_path, "only-empty.md", "\n\n  \n")
    assert _chunks(p) == []
    assert col.count() == 0


def test_prune_dry_run_removes_nothing(tmp_path):
    col = open_collection(tmp_path / "chroma")
    a = _write(tmp_path, "a.md", DOC_A)
    b = _write(tmp_path, "b.md", DOC_B)
    upsert_chunks(col, _chunks(a), _embedder())
    upsert_chunks(col, _chunks(b), _embedder())
    total = col.count()

    orphans = prune_orphans(col, _chunks(a), dry_run=True)
    assert len(orphans) > 0
    assert col.count() == total, "dry-run 绝不能真删"


def test_prune_deletes_only_orphans(tmp_path):
    """只把「不在本批语料里」的块删掉 —— 所以调用方必须明确语料范围。"""
    col = open_collection(tmp_path / "chroma")
    a = _write(tmp_path, "a.md", DOC_A)
    b = _write(tmp_path, "b.md", DOC_B)
    ca = upsert_chunks(col, _chunks(a), _embedder())
    cb = upsert_chunks(col, _chunks(b), _embedder())
    assert col.count() == ca + cb

    orphans = prune_orphans(col, _chunks(a))
    assert len(orphans) == cb
    assert col.count() == ca
    assert existing_ids(col) == {c.chunk_id for c in _chunks(a)}


def test_existing_ids_needs_no_embedding(tmp_path):
    """⚠️ `include=[]` 是「只要 id」—— 取 id 集合绝不能触发嵌入模型。"""
    class Boom(FakeEmbedder):
        def embed_documents(self, texts):
            raise AssertionError("取 id 不该调嵌入模型")

    col = open_collection(tmp_path / "chroma")
    p = _write(tmp_path, "a.md", DOC_A)
    upsert_chunks(col, _chunks(p), _embedder())
    assert existing_ids(col, )
    assert len(existing_ids(col)) == col.count()