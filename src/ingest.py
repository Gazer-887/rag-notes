"""语料加载与切块（裸写，不引入 LangChain 等框架）。

切块策略：先按 Markdown 标题层级切成语义块，块内超长时再按字符滑窗二次切分，
并保留标题路径（breadcrumb）作为上下文，供后续 embedding / 引用出处使用。

清洗规则实现（对应 `PLAN/语料方案-第一批-日记流水.md` R1-R11）：

    R2  metadata 推断   文件名 + 标题 → date / source_project / domain / doc_type / batch
    R3  块级日期        H1 篇章标题解析 → 继承前一篇章 → 回退文件名（跨日期文件必需）
    R4  篇章切分        H1 为篇章边界，篇章名进 heading_path 首位
    R5  自适应切块      有 H3 切 H3、无 H3 切 H2（按标题层级自然实现，无需特判）
    R6  表格整块化      连续表格行成一块；超长按行分组并**重复表头**
    R7  代码块保护      围栏代码块整块保留，不在中间切断（围栏内的 `#` 不误判为标题）
    R8  超长块滑窗      > max_chars 时滑窗切分（overlap），优先在换行 / 句号处断开
    R9  碎片合并        < min_chars 的正文碎片并入相邻同路径块；**合并不了就保留**

设计取舍（与方案文本的差异，已记录）：

  * R7 优先于 R9 —— 代码块 / 表格是原子语义单元，**不参与碎片合并**，避免被拆散
  * R9 兜底为「保留」而非「丢弃」—— 实测 38 个碎片全部是**有意义的导语 / 结论短句**
    （如「这一版差点带着一个假功能出厂」），丢弃即信息损失
  * metadata 严格 9 字段，**不并入**语料自带的 frontmatter 字段，防止 schema 漂移
    （schema 变更 = 索引全量重建，见 `NOTEBOOK/decisions/002` §二·二）
    ⚠️ **第 9 字段 `source_file` 是 2026-10-02 事后补的**，教训见 `chunk_markdown`：
    一次定死 8 个字段时**漏了溯源这一项**，而它恰恰是双层架构（decisions/005）的前提。
    ⇒ 「一次定死」不等于「一次想全」：**先列出「这份数据将来会被谁按什么维度查」再定字段**。

chunk_id 为**内容哈希** sha1(source + heading_path + text)，供增量入库「更新而非重复插入」。

用法：
    from ingest import load_corpus
    chunks = load_corpus("resources/synth_corpus")
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path

HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
FENCE_RE = re.compile(r"^(`{3,}|~{3,})")
FRONTMATTER_RE = re.compile(r"\A---[ \t]*\r?\n(.*?)\r?\n---[ \t]*\r?\n?", re.DOTALL)
TABLE_SEP_RE = re.compile(r"^\|?[\s:|-]+\|[\s:|-]*$")
# 纯分隔符 / 纯符号行（水平线、空白）—— 无信息量，成块即噪声
NOISE_RE = re.compile(r"^[\s\-*_=~·—–—]+$")

DEFAULT_MAX_CHARS = 600   # 单块上限，超出则滑窗再切
DEFAULT_OVERLAP = 80      # 滑窗重叠，避免语义被从中间截断
DEFAULT_MIN_CHARS = 80    # R9：低于此长度视为碎片，触发合并

# 日期解析（按优先级：完整年月日 → 两位年 → 月日）
# ⚠️ 边界断言只排除「后面跟数字」（防 `1.2.3` 四段版本号被截三段），
#    **不可**写成 `(?![\d.])` —— 那会连 `diary-26.09.12.md` 的 `.md` 一起误杀。
#    版本号 `0.13.3` 由「两位年不可紧跟在 `.` 之后」+ 月/日范围校验挡住。
_DATE_YMD = re.compile(r"(20\d{2})[-./](\d{1,2})[-./](\d{1,2})")
_DATE_YYMD = re.compile(r"(?<![\d.])(\d{2})[-./](\d{1,2})[-./](\d{1,2})(?!\d)")
_DATE_MD = re.compile(r"(?<!\d)(\d{1,2})[-/](\d{1,2})(?![\d])")

META_FIELDS = (
    "source_project", "domain", "doc_type", "date",
    "batch", "heading_path", "chunk_index", "chunk_id",
    "source_file",          # 2026-10-02 增补：引用溯源必需，见 chunk_markdown 处的说明
)


@dataclass
class Chunk:
    text: str
    source: str                       # 语料相对路径
    heading_path: list[str] = field(default_factory=list)
    meta: dict = field(default_factory=dict)
    kind: str = "paragraph"           # paragraph | code | table（运行时用，不进 meta）

    @property
    def breadcrumb(self) -> str:
        return " > ".join(self.heading_path)

    @property
    def chunk_id(self) -> str:
        return self.meta.get("chunk_id") or _content_hash(self.source, self.heading_path, self.text)


@dataclass
class _Block:
    """切块中间表示（尚未定 metadata）。"""
    kind: str
    text: str
    path: list[str]
    date: str | None


def _content_hash(source: str, heading_path: list[str], text: str) -> str:
    key = f"{source}\x1f{' > '.join(heading_path)}\x1f{text}"
    return hashlib.sha1(key.encode("utf-8")).hexdigest()


def parse_frontmatter(raw: str) -> tuple[dict, str]:
    """剥离 YAML frontmatter。只解析 `key: value` 与 [a, b] 形式的简单列表，够用即可。"""
    m = FRONTMATTER_RE.match(raw)
    if not m:
        return {}, raw
    meta: dict = {}
    for line in m.group(1).splitlines():
        if ":" not in line:
            continue
        key, _, value = line.partition(":")
        value = value.strip()
        if value.startswith("[") and value.endswith("]"):
            meta[key.strip()] = [v.strip() for v in value[1:-1].split(",") if v.strip()]
        else:
            meta[key.strip()] = value.strip("'\"")
    return meta, raw[m.end():]


def parse_date(text: str, default_year: int | None = None) -> str | None:
    """从任意文本解析 YYYY-MM-DD。

    依次尝试：完整年月日（2026-09-12）→ 两位年（26.09.12）→ 月日（09-13，需 default_year）。
    月 / 日越界即判为噪声（如版本号 `0.13.3`），返回 None。
    """
    if not text:
        return None
    m = _DATE_YMD.search(text)
    if m:
        y, mo, d = (int(g) for g in m.groups())
        if 1 <= mo <= 12 and 1 <= d <= 31:
            return f"{y:04d}-{mo:02d}-{d:02d}"
    m = _DATE_YYMD.search(text)
    if m:
        y, mo, d = (int(g) for g in m.groups())
        if 1 <= mo <= 12 and 1 <= d <= 31:
            return f"{2000 + y:04d}-{mo:02d}-{d:02d}"
    if default_year:
        m = _DATE_MD.search(text)
        if m:
            mo, d = (int(g) for g in m.groups())
            if 1 <= mo <= 12 and 1 <= d <= 31:
                return f"{default_year:04d}-{mo:02d}-{d:02d}"
    return None


def chunk_markdown(
    path: str | Path,
    *,
    max_chars: int = DEFAULT_MAX_CHARS,
    overlap: int = DEFAULT_OVERLAP,
    min_chars: int = DEFAULT_MIN_CHARS,
    source: str | None = None,
    source_project: str = "example",
    domain: str = "notes",
    doc_type: str = "diary",
    batch: str = "batch-001",
) -> list[Chunk]:
    """把一个 Markdown 文件切成 Chunk 列表（含 8 字段 metadata 与内容哈希 chunk_id）。"""
    path = Path(path)
    _, body = parse_frontmatter(path.read_text(encoding="utf-8"))
    src = source or path.as_posix()

    file_date = parse_date(path.name)
    file_year = int(file_date[:4]) if file_date else None

    blocks: list[_Block] = []
    heading_path: list[str] = []
    chapter_date: str | None = None
    buf: list[str] = []

    def flush_para() -> None:
        text = "\n".join(buf).strip()
        buf.clear()
        if not text or NOISE_RE.match(text):   # 纯分隔线 / 空白不成块
            return
        blocks.append(_Block("paragraph", text, list(heading_path), chapter_date or file_date))

    lines = body.splitlines()
    i, n = 0, len(lines)
    while i < n:
        line = lines[i]
        stripped = line.strip()

        # R7 代码块保护：围栏内整块吞掉（含其中的 `#` 行，避免误判为标题）
        m_fence = FENCE_RE.match(stripped)
        if m_fence:
            flush_para()
            fence_char = m_fence.group(1)[0]
            code = [line]
            i += 1
            while i < n:
                code.append(lines[i])
                if lines[i].strip().startswith(fence_char * 3):
                    i += 1
                    break
                i += 1
            blocks.append(_Block("code", "\n".join(code).strip(),
                                 list(heading_path), chapter_date or file_date))
            continue

        # R4 篇章切分 + R3 块级日期
        m_head = HEADING_RE.match(line)
        if m_head:
            flush_para()
            level = len(m_head.group(1))
            title = m_head.group(2)
            heading_path = heading_path[: level - 1] + [title]
            if level == 1:
                # 显式解析 > 继承前一篇章 > 回退文件名（chapter_date 为 None 时由 file_date 兜底）
                chapter_date = parse_date(title, default_year=file_year) or chapter_date
            i += 1
            continue

        # R6 表格整块化：连续 `|` 行收成一块
        if stripped.startswith("|"):
            flush_para()
            rows: list[str] = []
            while i < n and lines[i].strip().startswith("|"):
                rows.append(lines[i].rstrip())
                i += 1
            blocks.append(_Block("table", "\n".join(rows).strip(),
                                 list(heading_path), chapter_date or file_date))
            continue

        buf.append(line)
        i += 1
    flush_para()

    # R8 / R6：超长块二次切分
    expanded: list[_Block] = []
    for b in blocks:
        expanded.extend(_split_block(b, max_chars, overlap))

    # R9：碎片合并
    merged = _merge_tiny(expanded, min_chars, max_chars)

    # 组装 Chunk —— metadata 严格 9 字段（2026-10-02 由 8 增补 source_file，见下）
    out: list[Chunk] = []
    for idx, b in enumerate(merged):
        meta = {
            "source_project": source_project,
            "domain": domain,
            "doc_type": doc_type,
            "date": b.date or "",
            "batch": batch,
            "heading_path": " > ".join(b.path),
            "chunk_index": idx,
            "chunk_id": _content_hash(src, b.path, b.text),
            # ⚠️ 2026-10-02 增补（原 8 字段无文件名 → **引用溯源指不回去**）：
            # `date` 不能代替它 —— 实测 `diary-26.09.12` 含 09-12 与 09-13 两个日期，
            # 靠 date 反推文件名会把 09-13 的块指到不存在的 `diary-26.09.13`。
            # **指错的引用比没有引用更坏**（用户点进去发现没有，还以为自己记错了）。
            "source_file": src,
        }
        out.append(Chunk(text=b.text, source=src, heading_path=b.path, meta=meta, kind=b.kind))
    return out


def _split_block(b: _Block, max_chars: int, overlap: int) -> list[_Block]:
    if len(b.text) <= max_chars:
        return [b]
    if b.kind == "table":
        return _split_table(b, max_chars)
    if b.kind == "code":
        return _split_code(b, max_chars)
    return [_Block(b.kind, piece, b.path, b.date)
            for piece in _split_long(b.text, max_chars, overlap)]


def _split_table(b: _Block, max_chars: int) -> list[_Block]:
    """超长表格按行分组，**每组重复表头**（表头行 + 分隔行）—— 行脱离表头即失去语义。"""
    lines = b.text.splitlines()
    head: list[str] = []
    if len(lines) > 2 and TABLE_SEP_RE.match(lines[1].strip()):
        head = lines[:2]
    rows = lines[len(head):]
    out: list[str] = []
    cur: list[str] = []
    for r in rows:
        if cur and len("\n".join(head + cur + [r])) > max_chars:
            out.append("\n".join(head + cur))
            cur = [r]
        else:
            cur.append(r)
    if cur:
        out.append("\n".join(head + cur))
    return [_Block("table", t, b.path, b.date) for t in out]


def _split_code(b: _Block, max_chars: int) -> list[_Block]:
    """超长代码块按**整行**分组，不切行内。（实测最长代码块 307 字符，此分支仅作兜底。）"""
    out: list[str] = []
    cur: list[str] = []
    size = 0
    for ln in b.text.splitlines():
        add = len(ln) + 1
        if cur and size + add > max_chars:
            out.append("\n".join(cur))
            cur, size = [ln], add
        else:
            cur.append(ln)
            size += add
    if cur:
        out.append("\n".join(cur))
    return [_Block("code", t, b.path, b.date) for t in out]


def _merge_tiny(blocks: list[_Block], min_chars: int, max_chars: int) -> list[_Block]:
    """R9：正文碎片并入相邻同路径块（两遍：先向前，再向后）。

    代码块 / 表格不参与（R7 / R6 保护优先）；两遍都合并不了的碎片**保留**而非丢弃。

    为什么需要两遍：表格 / 代码块被拆成独立块后会**打断段落连续性**，
    碎片的前一块往往正是 table / code，向前合并接不住（实测漏掉 93/131 个碎片）。
    """
    if min_chars <= 0:
        return blocks

    def tiny(b: _Block) -> bool:
        return b.kind == "paragraph" and len(b.text) < min_chars

    def fits(a: _Block, b: _Block) -> bool:
        return len(a.text) + len(b.text) + 1 <= max_chars

    # 第一遍：并入前一个同路径 paragraph
    fwd: list[_Block] = []
    for b in blocks:
        if tiny(b) and fwd and fwd[-1].kind == "paragraph" and fwd[-1].path == b.path and fits(fwd[-1], b):
            p = fwd.pop()
            fwd.append(_Block(p.kind, f"{p.text}\n{b.text}", p.path, p.date))
        else:
            fwd.append(b)

    # 第二遍：仍为碎片的，并入后一个同路径 paragraph
    out: list[_Block] = []
    for b in fwd:
        if out and tiny(out[-1]) and b.kind == "paragraph" and out[-1].path == b.path and fits(out[-1], b):
            p = out.pop()
            out.append(_Block(b.kind, f"{p.text}\n{b.text}", b.path, b.date))
        else:
            out.append(b)
    return out


def _split_long(text: str, max_chars: int, overlap: int) -> list[str]:
    """超长文本滑窗切分；优先在换行或句号处断开，避免在句中硬切。"""
    if len(text) <= max_chars:
        return [text]
    out, start = [], 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        if end < len(text):  # 非最后一段，尝试回退到换行/句号
            cut = max(text.rfind("\n", start, end), text.rfind("。", start, end))
            if cut > start + max_chars // 2:
                end = cut + 1
        piece = text[start:end].strip()
        if piece:
            out.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return out


def load_corpus(root: str | Path, pattern: str = "**/*.md", **kwargs) -> list[Chunk]:
    """加载语料，返回按文件顺序拼接的 Chunk 列表。

    `root` 可以是**目录**（遍历）或**单个 .md 文件**（增量入库的入口 ——
    新增一篇笔记时不该被迫重扫整个目录，见 `index.upsert_incremental`）。

    kwargs 透传给 `chunk_markdown`（max_chars / overlap / min_chars / source_project 等）。
    """
    root = Path(root)
    if root.is_file():
        return chunk_markdown(root, source=root.name, **kwargs)
    chunks: list[Chunk] = []
    for file in sorted(root.glob(pattern)):
        # ⚠️ glob("**/*.md") 也会匹配**目录名**以 .md 结尾的条目
        # （真实语料出现过 `lat.md/` 这种目录），读目录会抛 PermissionError。
        if not file.is_file():
            continue
        chunks.extend(chunk_markdown(file, source=file.relative_to(root).as_posix(), **kwargs))
    return chunks
