"""P1-1 切块验收（全部跑在合成语料上，不触碰 notes/ 真笔记）。"""
from pathlib import Path

from ingest import chunk_markdown, load_corpus, parse_frontmatter

CORPUS = Path(__file__).resolve().parents[1] / "resources" / "synth_corpus"
SAMPLE = CORPUS / "ofdm-primer.md"


def test_frontmatter_is_stripped_and_parsed():
    meta, body = parse_frontmatter(SAMPLE.read_text(encoding="utf-8"))
    assert meta["title"] == "OFDM 基本原理"
    assert "多载波" in meta["tags"]
    assert not body.startswith("---")


def test_heading_path_is_kept():
    chunks = chunk_markdown(SAMPLE)
    paths = {c.breadcrumb for c in chunks}
    assert "OFDM 基本原理 > 循环前缀" in paths
    assert "OFDM 基本原理 > 主要缺点 > 峰均功率比高" in paths
    # 正文块不应把标题行本身混进去
    assert all(not c.text.lstrip().startswith("#") for c in chunks)


def test_long_block_is_split_by_window():
    big = chunk_markdown(SAMPLE, max_chars=200, overlap=40)
    normal = chunk_markdown(SAMPLE)
    assert len(big) > len(normal)
    assert all(len(c.text) <= 200 for c in big)
    assert big[0].meta["chunk_index"] == 0


def test_min_chars_drops_tiny_blocks():
    kept = chunk_markdown(SAMPLE, min_chars=50)
    assert all(len(c.text) >= 50 for c in kept)


def test_load_corpus_covers_all_files():
    chunks = load_corpus(CORPUS)
    assert {c.source for c in chunks} == {
        "mimo-basics.md",
        "nr-frame-structure.md",
        "ofdm-primer.md",
    }
    assert all(c.text.strip() for c in chunks)
    assert len(chunks) >= 10
