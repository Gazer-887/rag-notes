"""测验工具验收（全离线：题库加载与判分函数，不碰 Ollama/Chroma）。

重点护四件事：
1. kb 条目 frontmatter 的**嵌套** `source_loc.file` 抓得出来
   （`ingest.parse_frontmatter` 解析不了嵌套，quiz 自己抓）
2. 无 frontmatter 的文件被跳过，不会造出假题
3. 判分三层各自独立：知识层命中条目 / 原文层命中文件 / 篇章级命中片段
4. 跨 vault 溯源用 `origin_file` 而不是 `source_file`
   （知识层条目的 source_file 是条目自己，不是原文位置）
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import quiz  # noqa: E402
from retrieve import Hit  # noqa: E402


# ------------------------------------------------------------------ frontmatter 抓取

def test_kb_meta_extracts_nested_source_loc():
    raw = """---
title: 别另起一套
type: 教训
tags: [测试]
related: []
source_loc:
  file: diary-26.09.12.md
  section: 五、追加给以后的自己
  date: 26.09.12
status: verbatim
---
正文。"""
    title, src = quiz._kb_meta(raw)
    assert title == "别另起一套"
    assert src == "diary-26.09.12.md"


def test_kb_meta_returns_empty_when_missing():
    title, src = quiz._kb_meta("# 没有 frontmatter 的普通 md")
    assert title == "" and src == ""


# ------------------------------------------------------------------ 题库加载

def test_clean_title_strips_markdown_noise():
    """题库标题是原句：带 ` ** … 是常态，拼进问句会读出书面语事故。"""
    assert quiz._clean_title("`executableWillLaunchAtLogin…") == "executableWillLaunchAtLogin"
    assert quiz._clean_title("**不删，只挪一个指针**。") == "不删，只挪一个指针"
    assert quiz._clean_title("mock 越干净，盲区越大——测试全绿不等于链路正确。") == "mock 越干净，盲区越大——测试全绿不等于链路正确"


def _write_entry(d: Path, name: str, title: str, src: str) -> None:
    d.joinpath(name).write_text(
        f"---\ntitle: {title}\ntype: 概念\nsource_loc:\n  file: {src}\n  section: 一、起因\nstatus: verbatim\n---\n正文。",
        encoding="utf-8")


def test_load_kb_questions_builds_concept_questions(tmp_path):
    _write_entry(tmp_path, "假绿灯.md", "假绿灯", "diary-26.09.12.md")
    _write_entry(tmp_path, "别另起一套.md", "别另起一套", "diary-26.09.12.md")
    tmp_path.joinpath("说明.md").write_text("# 这不是条目，没有 frontmatter\n", encoding="utf-8")

    qs = quiz.load_kb_questions(tmp_path)
    assert len(qs) == 2                                  # 说明.md 被跳过
    q = next(x for x in qs if x["expect_kb"] == "假绿灯.md")
    assert q["kind"] == "概念题"
    assert q["question"] == "《假绿灯》讲的是什么？"
    assert q["question_bare"] == "假绿灯"
    assert q["expect_doc"] == "diary-26.09.12.md"


def test_load_golden_questions_parses_real_golden():
    qs = quiz.load_golden_questions()
    assert len(qs) >= 20                                 # 黄金集 25 题（容错下限）
    assert all(q["expect_doc"].startswith("diary-") for q in qs)
    assert all(q["expect_kb"] is None for q in qs)


# ------------------------------------------------------------------ 判分

def _kb_hit(entry_file: str, origin: str, rank_src: str = "") -> Hit:
    return Hit(chunk_id=f"kb:{entry_file}", text="t", score=0.9,
               meta={"doc_type": "kb_entry", "source_file": entry_file,
                     "src_file": origin, "heading_path": "判据"})


def _src_hit(doc: str) -> Hit:
    return Hit(chunk_id=f"s:{doc}", text="t", score=0.8,
               meta={"source_file": doc, "heading_path": "2026-09-12 · 下半程 > 六、假绿灯"})


def test_judge_kb_question_hits_entry_and_origin():
    q = {"expect_kb": "假绿灯.md", "expect_doc": "diary-26.09.12.md", "expect_fragments": None}
    hits = [_src_hit("diary-26.09.12.md"), _kb_hit("假绿灯.md", "diary-26.09.12.md")]
    j = quiz.judge(hits, q)
    assert j["kb_rank"] == 2                             # 条目排第 2
    assert j["doc_rank"] == 1                            # 原文层第 1 就命中


def test_judge_kb_miss_when_entry_not_recalled():
    q = {"expect_kb": "假绿灯.md", "expect_doc": "diary-26.09.12.md", "expect_fragments": None}
    j = quiz.judge([_src_hit("diary-26.09.20.md")], q)
    assert j["kb_rank"] is None and j["doc_rank"] is None


def test_judge_uses_origin_file_not_source_file_for_doc():
    """⚠️ 跨 vault：条目 source_file 是条目名，原文位置在 src_file ⇒ 判分必须用 origin_file。
    若误用 source_file，「原文层命中」会永远判 False（条目文件名 != 日记文件名）。"""
    q = {"expect_kb": "假绿灯.md", "expect_doc": "diary-26.09.12.md", "expect_fragments": None}
    hit = _kb_hit("假绿灯.md", "diary-26.09.12.md")
    assert Path(hit.origin_file).name == "diary-26.09.12.md"      # origin_file 走 src_file
    assert quiz.judge([hit], q)["doc_rank"] == 1


def test_judge_fragment_level_for_golden_questions():
    q = {"expect_kb": None, "expect_doc": "diary-26.09.12.md", "expect_fragments": ["假绿灯"]}
    j = quiz.judge([_src_hit("diary-26.09.12.md")], q)
    assert j["doc_rank"] == 1 and j["frag_rank"] == 1
    j2 = quiz.judge([_src_hit("diary-26.09.12.md")], {"expect_kb": None,
                                                      "expect_doc": "diary-26.09.12.md",
                                                      "expect_fragments": ["不存在的片段"]})
    assert j2["doc_rank"] == 1 and j2["frag_rank"] is None


# ------------------------------------------------------------------ 统计

def test_avg_rank_ignores_misses():
    assert quiz._avg_rank([1, 3, None, None]) == 2.0
    assert quiz._avg_rank([None, None]) is None
