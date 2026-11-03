"""原文层入库验收（FakeEmbedder，不依赖 Ollama，可离线跑）。"""
from embed import DEFAULT_QUERY_INSTRUCTION, OllamaEmbedder
from index import index_text, open_collection, upsert_chunks
from ingest import chunk_markdown

DOC = "# 篇章\n\n## 节\n\n" + "正文内容。" * 30


class FakeEmbedder:
    """确定性假向量：只依赖文本内容，不联网、不占显存。"""
    dim = 8

    def _vec(self, text: str):
        h = sum(ord(ch) for ch in text)
        return [float((h + i) % 97) / 97 for i in range(self.dim)]

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


class _Resp:
    def __init__(self, n, dim):
        self.data = [type("D", (), {"embedding": [0.0] * dim})() for _ in range(n)]


class _FakeOpenAI:
    """记录每次调用的 input，用于断言前缀拼接行为。"""

    def __init__(self):
        self.calls: list[list[str]] = []
        outer = self

        class _Emb:
            def create(self, model, input):
                outer.calls.append(list(input))
                return _Resp(len(input), 1024)

        self.embeddings = _Emb()


def _chunks(tmp_path):
    p = tmp_path / "d.md"
    p.write_text(DOC, encoding="utf-8")
    return chunk_markdown(p, source_project="proj")


# ------------------------------------------------------------------ 红线

def test_collection_disables_chroma_default_embedding_function(tmp_path):
    """⚠️ 红线：默认嵌入函数必须被真正禁掉，否则 Chroma 会联网下 ONNX 模型。"""
    col = open_collection(tmp_path / "chroma")
    ef = getattr(col, "_embedding_function", None)
    assert ef is None, f"默认嵌入函数未被禁用，实际为 {type(ef)}"


# ------------------------------------------------------------------ 写入

def test_upsert_writes_all_chunks(tmp_path):
    chunks = _chunks(tmp_path)
    col = open_collection(tmp_path / "chroma")
    n = upsert_chunks(col, chunks, FakeEmbedder())
    assert n == len(chunks)
    assert col.count() == len(chunks)


def test_metadata_roundtrip(tmp_path):
    chunks = _chunks(tmp_path)
    col = open_collection(tmp_path / "chroma")
    upsert_chunks(col, chunks, FakeEmbedder())
    got = col.get(ids=[chunks[0].chunk_id], include=["metadatas", "documents"])
    meta = got["metadatas"][0]
    assert meta["source_project"] == "proj"
    assert meta["heading_path"] == "篇章 > 节"
    assert meta["chunk_id"] == chunks[0].chunk_id
    assert set(meta) == set(chunks[0].meta)


def test_upsert_is_idempotent(tmp_path):
    """内容哈希作 ID ⇒ 重复入库是「更新」而非「重复插入」（增量入库的地基）。"""
    chunks = _chunks(tmp_path)
    col = open_collection(tmp_path / "chroma")
    upsert_chunks(col, chunks, FakeEmbedder())
    before = col.count()
    upsert_chunks(col, chunks, FakeEmbedder())      # 再入一遍
    assert col.count() == before


# ------------------------------------------------- 检索文本 / 生成文本分离

def test_documents_hold_clean_text_while_vector_uses_breadcrumb(tmp_path):
    chunks = _chunks(tmp_path)
    col = open_collection(tmp_path / "chroma")
    upsert_chunks(col, chunks, FakeEmbedder())
    doc = col.get(ids=[chunks[0].chunk_id], include=["documents"])["documents"][0]
    # documents 是干净原文（不含路径），否则模型会把路径当内容读
    assert doc == chunks[0].text
    assert "篇章 > 节" not in doc
    # 而向量化输入确实拼了路径（B 方案）
    assert index_text(chunks[0]).startswith("篇章 > 节\n")


def test_query_gets_instruction_prefix_but_passage_does_not():
    emb = OllamaEmbedder()
    fake = _FakeOpenAI()
    emb._client = fake
    emb.embed_documents(["正文"])
    emb.embed_query("假绿灯是什么？")
    assert fake.calls[0] == ["正文"]                                            # passage 不拼
    assert fake.calls[1] == [f"{DEFAULT_QUERY_INSTRUCTION}假绿灯是什么？"]        # query 拼


def test_ollama_embedder_batches(tmp_path):
    emb = OllamaEmbedder(batch_size=3)
    fake = _FakeOpenAI()
    emb._client = fake
    emb.embed_documents([f"文本{i}" for i in range(7)])
    assert [len(c) for c in fake.calls] == [3, 3, 1]                            # 分批正确


def test_upsert_dedupes_same_id_within_batch(tmp_path):
    """同批出现相同 chunk_id 时不能原样传给 Chroma —— 它会抛 DuplicateIDError。"""
    chunks = _chunks(tmp_path)
    col = open_collection(tmp_path / "chroma")
    n = upsert_chunks(col, [chunks[0], chunks[0]], FakeEmbedder())
    assert n == 1
    assert col.count() == 1
