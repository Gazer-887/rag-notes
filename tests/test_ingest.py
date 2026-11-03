"""切块器验收（全部跑在合成语料 / 临时文件上，不触碰 notes/ 真笔记）。"""
from pathlib import Path

from ingest import META_FIELDS, chunk_markdown, load_corpus, parse_date, parse_frontmatter

CORPUS = Path(__file__).resolve().parents[1] / "resources" / "synth_corpus"
SAMPLE = CORPUS / "ofdm-primer.md"


def _write(tmp_path, name: str, text: str) -> Path:
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return p


# ---------------------------------------------------------------- P1-1 基线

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


def test_min_chars_merges_tiny_blocks():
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


# ---------------------------------------------------------------- R3 块级日期

def test_parse_date_handles_three_formats():
    assert parse_date("2026-09-12 · 立项日") == "2026-09-12"
    assert parse_date("diary-26.09.12.md") == "2026-09-12"
    assert parse_date("09-13", default_year=2026) == "2026-09-13"


def test_parse_date_rejects_version_numbers_and_times():
    assert parse_date("（0.13.3）") is None
    assert parse_date("07:00–09:30") is None
    assert parse_date("下半程追加 · 一次拖拽失败挖出的四个洞（0.13.3）") is None


def test_block_level_date_parses_inherits_and_falls_back(tmp_path):
    """跨日期实锤场景：显式解析 > 继承前一篇章 > 回退文件名。"""
    p = _write(tmp_path, "diary-26.09.12.md", "\n".join([
        "# 2026-09-12 · 正篇",
        "正文甲。" * 40,
        "# 下半程（07:00–09:30）· 无日期篇章",
        "正文乙。" * 40,
        "# 追加（当晚六 · 09-13 凌晨）：跨日追加",
        "正文丙。" * 40,
    ]))
    dates = {c.heading_path[0]: c.meta["date"] for c in chunk_markdown(p)}
    assert dates["2026-09-12 · 正篇"] == "2026-09-12"
    assert dates["下半程（07:00–09:30）· 无日期篇章"] == "2026-09-12"   # 继承
    assert dates["追加（当晚六 · 09-13 凌晨）：跨日追加"] == "2026-09-13"  # 显式覆盖


def test_date_falls_back_to_filename_when_h1_has_none(tmp_path):
    p = _write(tmp_path, "diary-26.09.17.md", "# diary-26.09.17\n\n" + "正文。" * 40)
    chunks = chunk_markdown(p)
    assert chunks and all(c.meta["date"] == "2026-09-17" for c in chunks)


# ---------------------------------------------------------------- R4 篇章切分

def test_h1_chapter_leads_heading_path(tmp_path):
    p = _write(tmp_path, "c.md", "# 正篇\n\n## 一节\n\n### 小节\n\n" + "内容。" * 40)
    chunks = chunk_markdown(p)
    assert chunks[0].heading_path == ["正篇", "一节", "小节"]
    assert chunks[0].meta["heading_path"] == "正篇 > 一节 > 小节"


# ---------------------------------------------------------------- R6 表格

def test_table_stays_in_one_chunk(tmp_path):
    table = "\n".join([
        "| 步 | 动作 | 结论 |",
        "|---|---|---|",
        "| 1 | 复制函数跑一遍 | 边界逻辑不是元凶 |",
        "| 2 | CDP 真手势重验 | 渲染层没问题 |",
    ])
    p = _write(tmp_path, "t.md", f"# 篇章\n\n## 节\n\n{table}\n")
    tbl = [c for c in chunk_markdown(p) if c.kind == "table"]
    assert len(tbl) == 1
    assert "| 步 | 动作 | 结论 |" in tbl[0].text
    assert "边界逻辑不是元凶" in tbl[0].text


def test_long_table_splits_with_repeated_header(tmp_path):
    head = "| 列一 | 列二 |\n|---|---|"
    body = "\n".join(f"| 值{i} | {'x' * 60} |" for i in range(20))
    p = _write(tmp_path, "t.md", f"# 篇章\n\n{head}\n{body}\n")
    tbl = [c for c in chunk_markdown(p, max_chars=300) if c.kind == "table"]
    assert len(tbl) > 1
    assert all("| 列一 | 列二 |" in c.text for c in tbl)   # 每组都带表头
    assert all(len(c.text) <= 300 for c in tbl)


# ---------------------------------------------------------------- R7 代码块

def test_code_fence_is_protected_and_hash_inside_is_not_a_heading(tmp_path):
    p = _write(tmp_path, "c.md", "\n".join([
        "# 篇章",
        "说明文字。" * 30,
        "```python",
        "# 这是代码里的注释，不是标题",
        "def f():",
        "    return 1",
        "```",
        "后续文字。" * 30,
    ]))
    chunks = chunk_markdown(p)
    code = [c for c in chunks if c.kind == "code"]
    assert len(code) == 1
    assert "# 这是代码里的注释，不是标题" in code[0].text
    assert "def f():" in code[0].text
    # 围栏内的 `#` 不得被当成标题切出去
    assert all(c.heading_path == ["篇章"] for c in chunks)


# ---------------------------------------------------------------- R9 碎片合并

def test_tiny_paragraph_merges_into_previous(tmp_path):
    p = _write(tmp_path, "s.md", "# 篇章\n\n## 节\n\n" + "这是一个足够长的段落，" * 15 + "\n短句。")
    chunks = chunk_markdown(p, min_chars=80)
    assert len(chunks) == 1
    assert chunks[0].text.endswith("短句。")


def test_tiny_code_block_is_not_merged(tmp_path):
    p = _write(tmp_path, "s.md", "# 篇章\n\n" + "一个足够长的段落。" * 20 + "\n```\nx = 1\n```\n")
    chunks = chunk_markdown(p, min_chars=80)
    assert [c.kind for c in chunks] == ["paragraph", "code"]


# ---------------------------------------------------------------- metadata

def test_metadata_has_exactly_the_eight_fixed_fields(tmp_path):
    p = _write(tmp_path, "m.md", "# 篇章\n\n" + "内容。" * 30)
    chunks = chunk_markdown(p, source_project="proj", domain="ai", doc_type="diary", batch="b1")
    assert set(chunks[0].meta) == set(META_FIELDS)
    assert chunks[0].meta["source_project"] == "proj"
    assert chunks[0].meta["domain"] == "ai"
    assert chunks[0].meta["doc_type"] == "diary"
    assert chunks[0].meta["batch"] == "b1"
    assert len(chunks[0].meta["chunk_id"]) == 40


def test_chunk_id_is_content_hash_not_index(tmp_path):
    body = "# 篇章\n\n" + "同样的内容。" * 30
    a = _write(tmp_path, "a.md", body)
    b = _write(tmp_path, "b.md", body)
    ca, cb = chunk_markdown(a), chunk_markdown(b)
    # source 参与哈希 ⇒ 同内容不同来源 id 不同
    assert ca[0].chunk_id != cb[0].chunk_id
    # 同文件重复切分 ⇒ id 稳定（增量入库靠它判「更新」而非「重复插入」）
    assert chunk_markdown(a)[0].chunk_id == ca[0].chunk_id


def test_load_corpus_passes_metadata_through(tmp_path):
    _write(tmp_path, "x.md", "# 篇章\n\n" + "内容。" * 30)
    chunks = load_corpus(tmp_path, source_project="proj")
    assert chunks and all(c.meta["source_project"] == "proj" for c in chunks)


def test_load_corpus_skips_directory_named_like_markdown(tmp_path):
    """真实语料里出现过 `lat.md/` 这种目录；glob("**/*.md") 会把它当文件返回。

    读目录会抛 PermissionError，整批入库失败 —— 必须只收 is_file() 的条目。
    """
    _write(tmp_path, "real.md", "# 篇章\n\n" + "内容。" * 30)
    (tmp_path / "lat.md").mkdir()
    (tmp_path / "lat.md" / "inner.md").write_text("# 内层\n\n" + "内层内容。" * 30, encoding="utf-8")
    chunks = load_corpus(tmp_path)
    sources = {c.source for c in chunks}
    assert "real.md" in sources
    assert "lat.md/inner.md" in sources
    assert all(not s.endswith("lat.md") for s in sources)
