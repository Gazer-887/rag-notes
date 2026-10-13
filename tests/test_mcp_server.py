"""MCP 服务器（给 AI 用的知识库插头）验收（全离线，Fake 设施）。

护四条纪律：
1. `search` 输出**带编号的材料清单**（编号与 ask 口径一致，含常驻修订提示）
2. 空结果给友好文案（不是空字符串/异常）
3. `list_projects` 如实计数
4. 库不存在 → `ToolError`（工具级错误：客户端看到友好文案而非协议崩溃）

协议层（initialize / tools/call 的 JSON-RPC 往返）不在单元测试范围 ——
由真机验收脚本覆盖（见 PLAN 台账 2026-10-13 条）。
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from mcp.server.mcpserver import MCPServer  # noqa: E402
from mcp.server.mcpserver.exceptions import ToolError  # noqa: E402
from mcp_server import NoteBase, build_server  # noqa: E402
from retrieve import Hit  # noqa: E402


class FakeCol:
    def __init__(self, rows):
        self.rows = rows

    def get(self, where=None, include=None):
        return {"ids": [r["id"] for r in self.rows],
                "documents": [r["doc"] for r in self.rows],
                "metadatas": [r["meta"] for r in self.rows]}

    def count(self):
        return len(self.rows)


class FakeClient:
    def __init__(self, cols):
        self.cols = cols

    def get_collection(self, name):
        return self.cols[name]


class FakeRetriever:
    def __init__(self, hits):
        self.hits = hits
        self.calls = []

    def search(self, query, *, k, where=None):
        self.calls.append({"query": query, "k": k, "where": where})
        return self.hits


def _hit(text: str, file: str = "diary-26.09.12.md") -> Hit:
    return Hit(chunk_id=f"c:{text[:6]}", text=text, score=0.5,
               meta={"source_file": file, "heading_path": "2026-09-12 · 下半程 > 六"})


def _nb(hits=None, metas=None) -> NoteBase:
    """绕过 _ensure 的注入口（协议/网络层不在单元测试范围）。"""
    nb = NoteBase(Path("no-such-dir-for-tests"))
    rows = [{"id": f"m{i}", "doc": "", "meta": m} for i, m in enumerate(metas or [])]
    nb._client = FakeClient({"source_chunks": FakeCol(rows)})
    nb._retriever = FakeRetriever(hits or [])
    nb._pinned = []
    nb._n_source = len(rows)
    nb._n_kb = 0
    return nb


def test_search_returns_numbered_materials():
    nb = _nb(hits=[_hit("假绿灯是一类假阳性。"), _hit("验证口径太窄会造假绿。")])
    out = nb.search("假绿灯", k=2)
    assert "【rag-notes 材料】" in out
    assert "[1] 来源" in out and "[2] 来源" in out
    assert "假绿灯是一类假阳性。" in out


def test_search_passes_project_filter_and_k():
    nb = _nb(hits=[_hit("x")])
    nb.search("q", k=3, project="terms")
    call = nb._retriever.calls[0]
    assert call["where"] == {"source_project": "terms"}
    assert call["k"] == 3


def test_search_empty_hits_friendly():
    out = _nb(hits=[]).search("不存在的词")
    assert "没有找到" in out


def test_list_projects_counts():
    metas = [{"source_project": "proj-a"}, {"source_project": "proj-a"},
             {"source_project": "terms"}, {}]
    out = _nb(metas=metas).list_projects()
    assert "4 块" in out
    assert "proj-a：2 块" in out and "terms：1 块" in out and "(未标注)：1 块" in out


def test_missing_persist_raises_tool_error():
    with pytest.raises(ToolError):
        NoteBase(Path("no-such-dir-for-tests"))._ensure()


def test_build_server_ok():
    assert isinstance(build_server(_nb()), MCPServer)
