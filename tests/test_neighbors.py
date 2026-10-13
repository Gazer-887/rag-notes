"""章节内邻块扩展验收（全离线，Fake 设施）。

护四条纪律 + 三个边界：
1. 邻块只跟在**自己的主块**之后（顺序：主块 → 其邻块 → 下一主块）
2. **主块序列不受影响** —— 判分/编号口径与扩展前完全一致（这是硬约束）
3. 全局去重：已是主块 / 被多主块共享的邻块，只出现一次
4. 邻块带 `ctx_of` 标记；qa 层据此**不编号、不列出处**
5. 边界：默认关（行为与扩展前逐字节一致）；kb 条目命中不扩展；单块无邻居不炸
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from qa import Answer, build_context, build_system, format_answer  # noqa: E402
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


class FakeClient:
    def __init__(self, names, cols):
        self.names, self.cols = names, cols

    def list_collections(self):
        return [type("C", (), {"name": n})() for n in self.names]

    def get_collection(self, name):
        return self.cols[name]


def _src(name: str, dist: float, idx: int = 0, file: str | None = None) -> dict:
    """原文块。`chunk_index` 是文件内 0 起连续整数（真实数据形态，2026-10-13 实测）。"""
    return {"id": f"s:{name}", "doc": f"原文《{name}》", "dist": dist,
            "meta": {"source_file": file or f"{name}.md", "source_project": "example",
                     "chunk_index": idx,
                     "heading_path": "2026-09-12 · 下半程 > 六"}}


def _kb(name: str, dist: float) -> dict:
    return {"id": f"kb:{name}", "doc": f"条目《{name}》正文", "dist": dist,
            "meta": {"doc_type": "kb_entry", "source_file": f"{name}.md",
                     "src_file": "diary-26.09.12.md", "related": "",
                     "heading_path": name}}


def _client(kb_rows, src_rows):
    return FakeClient(["source_chunks", "kb_entries"],
                      {"kb_entries": FakeCol(kb_rows), "source_chunks": FakeCol(src_rows)})


def _retr(kb_rows, src_rows, **kw):
    return HybridRetriever(_client(kb_rows, src_rows), FakeEmb(), **kw)


THREE = [  # 同文件三块：A1 最近，A2 次之，A0 最远
    _src("A1", 0.10, idx=1, file="diary-A.md"),
    _src("A2", 0.20, idx=2, file="diary-A.md"),
    _src("A0", 0.50, idx=0, file="diary-A.md"),
]


# ------------------------------------------------------------------ 核心纪律

def test_neighbors_follow_own_block():
    """A1 命中：邻块 A0/A2 跟在 A1 后面，且都带 ctx_of 指向 A1。"""
    hits = _retr([], list(THREE), expand_neighbors=True).search("x", k=1)
    ids = [h.chunk_id for h in hits]
    assert ids[0] == "s:A1"
    assert set(ids[1:]) == {"s:A0", "s:A2"}          # 邻块只跟在自己主块后
    ctx = [h for h in hits if h.meta.get("ctx_of")]
    assert all(h.meta["ctx_of"] == "s:A1" for h in ctx)


def test_main_sequence_unchanged():
    """主块序列（判分口径）与关掉扩展时**完全一致**，邻块只追加不挤占。"""
    off = _retr([], list(THREE)).search("x", k=3)
    on = _retr([], list(THREE), expand_neighbors=True).search("x", k=3)
    main_on = [h.chunk_id for h in on if not h.meta.get("ctx_of")]
    assert main_on == [h.chunk_id for h in off]


def test_shared_neighbor_dedup():
    """A1、A2 都命中且互为邻居：每个邻块只出现一次。"""
    hits = _retr([], list(THREE), expand_neighbors=True).search("x", k=2)
    ids = [h.chunk_id for h in hits]
    assert ids.count("s:A0") == 1
    assert ids.count("s:A1") == 1 and ids.count("s:A2") == 1


def test_default_off_identical():
    """默认关：没有任何 ctx 块（回归保护 —— 默认路径零扰动）。"""
    hits = _retr([], list(THREE)).search("x", k=3)
    assert all("ctx_of" not in h.meta for h in hits)
    assert len(hits) == 3


# ------------------------------------------------------------------ 边界

def test_kb_hit_not_expanded():
    """kb 条目命中不产生邻块（source_file 是条目名，不在原文查找表里）。"""
    hits = _retr([_kb("某条目", 0.10)], [_src("B0", 0.55, idx=0, file="diary-B.md")],
                 expand_neighbors=True).search("x", k=5)
    assert hits[0].chunk_id == "kb:某条目"
    assert all("ctx_of" not in h.meta for h in hits)


def test_lone_block_no_neighbor():
    """单块文件：±1 都不存在 ⇒ 无邻块，不炸。"""
    hits = _retr([], [_src("B0", 0.10, idx=0, file="diary-B.md")],
                 expand_neighbors=True).search("x", k=1)
    assert len(hits) == 1


def test_no_chunk_index_no_crash():
    """缺 chunk_index 的块（旧数据）⇒ 跳过扩展，不炸。"""
    row = _src("C0", 0.10, idx=0, file="diary-C.md")
    del row["meta"]["chunk_index"]
    hits = _retr([], [row], expand_neighbors=True).search("x", k=1)
    assert [h.chunk_id for h in hits] == ["s:C0"]


# ------------------------------------------------------------------ qa 层

def _hit(cid: str, text: str, **meta) -> Hit:
    base = {"source_file": "diary-A.md", "heading_path": "2026-09-12 · 下半程 > 六"}
    return Hit(chunk_id=cid, text=text, meta={**base, **meta}, score=0.0)


def test_build_context_skips_ctx_numbering():
    """主块编号连续，ctx 块渲染为「同章节上下文」且不占编号。"""
    ctx = build_context([_hit("s:A1", "正文一"), _hit("s:A0", "邻块文", ctx_of="s:A1"),
                         _hit("s:B0", "正文二")])
    assert "[1] 来源" in ctx and "[2] 来源" in ctx
    assert "[3]" not in ctx
    assert "（同章节上下文" in ctx


def test_format_answer_skips_ctx():
    """出处清单只列主块，编号与答案里的 [n] 对齐。"""
    ans = Answer(question="q", text="结论一 [1]，结论二 [2]",
                 hits=[_hit("s:A1", "正文一"), _hit("s:A0", "邻块文", ctx_of="s:A1"),
                       _hit("s:B0", "正文二")])
    out = format_answer(ans)
    assert "[1]" in out and "[2]" in out and "[3]" not in out
    assert "邻块文" not in out


def test_system_prompt_ctx_rule_conditional():
    """ctx 规则只在 has_ctx 时注入 —— 默认 prompt 一字不变。"""
    assert "同章节上下文" not in build_system()
    assert "同章节上下文" not in build_system("某项目")
    assert "同章节上下文" in build_system(has_ctx=True)
