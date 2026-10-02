"""知识层抽取管线的离线测试（不连 Ollama）。

覆盖两套解析/去重逻辑：
- `auto` 模式：`parse_candidates`（JSON 容错）
- `half` 模式：`parse_points`（一行一条）+ `dedupe_scored`（向量去重）
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from extract import (          # noqa: E402
    dedupe_scored,
    parse_candidates,
    parse_points,
    quote_similarity,
)


# ------------------------------------------------------------ parse_candidates

def test_parse_candidates_tolerates_code_fence_and_preamble():
    raw = "好的，我来看看：\n```json\n[{\"title\": \"A\", \"type\": \"概念\"}]\n```\n以上。"
    got = parse_candidates(raw)
    assert len(got) == 1 and got[0]["title"] == "A"


def test_parse_candidates_returns_empty_on_garbage():
    assert parse_candidates("完全没有 JSON") == []


def test_parse_candidates_drops_items_without_title():
    raw = '[{"title": "A"}, {"type": "概念"}]'
    assert len(parse_candidates(raw)) == 1


# ---------------------------------------------------------------- parse_points

def test_parse_points_with_brackets():
    got = parse_points("[概念] RAG = 检索增强生成。\n[方法] 先跑一遍再改。")
    assert [g["type"] for g in got] == ["概念", "方法"]
    assert got[0]["quote"] == "RAG = 检索增强生成。"


def test_parse_points_without_brackets():
    """⚠️ 回归：qwen3.5:4b 会**随机丢掉方括号**（2026-10-02 实测）。

    旧正则要求「类型必须带方括号」⇒ 这类输出整片判 0 点且**不报错**，
    极易被误读成「模型什么都没抽出来」。括号只是格式，语义还在，必须容忍。
    """
    got = parse_points("概念 RAG = 检索增强生成。\n方法 先跑一遍再改。")
    assert [g["type"] for g in got] == ["概念", "方法"]
    assert got[0]["quote"] == "RAG = 检索增强生成。"


def test_parse_points_tolerates_bullet_fullwidth_bracket_and_colon():
    got = parse_points("- 【概念】：RAG 是开卷考试。\n* [方法] 先跑一遍。")
    assert [g["type"] for g in got] == ["概念", "方法"]
    assert got[0]["quote"] == "RAG 是开卷考试。"


def test_parse_points_ignores_prose_and_unknown_types():
    got = parse_points("这一段没有可迁移的知识。\n[随笔] 今天心情不错。")
    assert got == []


# --------------------------------------------------------------- dedupe_scored

class _FakeEmbedder:
    """极简替身：按字符集合做 one-hot，够验证「完全相同的 quote 必被判重」。"""

    def embed_documents(self, texts):
        vocab = sorted({ch for t in texts for ch in t})
        idx = {ch: i for i, ch in enumerate(vocab)}
        out = []
        for t in texts:
            v = [0.0] * len(vocab)
            for ch in t:
                v[idx[ch]] += 1.0
            out.append(v)
        return out


def _pair(quote: str, sim: float = 1.0):
    return ({"quote": quote}, None, sim)


def test_dedupe_scored_drops_verbatim_duplicates():
    """⚠️ 回归：run_half 此前根本没接去重，逐字相同的句子原样留在清单里。"""
    pairs = [_pair("全能靠生态不靠自研"), _pair("全能靠生态不靠自研"), _pair("先跑一遍再改")]
    got = dedupe_scored(pairs, _FakeEmbedder())
    assert len(got) == 2


def test_dedupe_scored_keeps_distinct_points():
    pairs = [_pair("RAG 是开卷考试"), _pair("切块先看分布"), _pair("默认嵌入函数必须显式禁用")]
    assert len(dedupe_scored(pairs, _FakeEmbedder())) == 3


def test_dedupe_scored_keeps_longer_quote_when_similar():
    pairs = [_pair("RAG 是开卷"), _pair("RAG 是开卷考试，答之前先翻资料库")]
    got = dedupe_scored(pairs, _FakeEmbedder(), threshold=0.5)
    assert len(got) == 1 and "资料库" in got[0][0]["quote"]


def test_dedupe_scored_handles_empty_and_single():
    assert dedupe_scored([], _FakeEmbedder()) == []
    assert len(dedupe_scored([_pair("只有一条")], _FakeEmbedder())) == 1


# ------------------------------------------------------------ quote_similarity

def test_quote_similarity_is_one_when_verbatim():
    src = "RAG 就是开卷考试，答之前先去资料库翻。"
    assert quote_similarity("RAG 就是开卷考试", src) == 1.0


def test_quote_similarity_low_on_paraphrase():
    src = "先把分布跑出来再看异常块，这是检索质量的第一嫌疑。"
    assert quote_similarity("模型幻觉严重，必须人工核对", src) < 0.6


def test_quote_similarity_zero_on_empty():
    assert quote_similarity("", "任意原文") == 0.0
