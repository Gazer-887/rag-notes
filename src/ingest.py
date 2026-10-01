"""P1-1 语料加载与切块（裸写，不引入 LangChain 等框架）。

切块策略：先按 Markdown 标题层级切成语义块，块内超长时再按字符滑窗二次切分，
并保留标题路径（breadcrumb）作为上下文，供后续 embedding / 引用出处使用。

用法：
    from ingest import load_corpus
    chunks = load_corpus("resources/synth_corpus")
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
FRONTMATTER_RE = re.compile(r"\A---[ \t]*\r?\n(.*?)\r?\n---[ \t]*\r?\n?", re.DOTALL)

DEFAULT_MAX_CHARS = 600   # 单块上限，超出则滑窗再切
DEFAULT_OVERLAP = 80      # 滑窗重叠，避免语义被从中间截断
DEFAULT_MIN_CHARS = 0     # 过短块是否丢弃（0 = 全保留）


@dataclass
class Chunk:
    text: str
    source: str                       # 语料相对路径
    heading_path: list[str] = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    @property
    def breadcrumb(self) -> str:
        return " > ".join(self.heading_path)

    @property
    def chunk_id(self) -> str:
        return f"{self.source}#{self.meta.get('chunk_index', 0)}"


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


def chunk_markdown(
    path: str | Path,
    *,
    max_chars: int = DEFAULT_MAX_CHARS,
    overlap: int = DEFAULT_OVERLAP,
    min_chars: int = DEFAULT_MIN_CHARS,
    source: str | None = None,
) -> list[Chunk]:
    """把一个 Markdown 文件切成 Chunk 列表。"""
    path = Path(path)
    meta, body = parse_frontmatter(path.read_text(encoding="utf-8"))
    src = source or path.as_posix()

    chunks: list[Chunk] = []
    heading_path: list[str] = []
    buf: list[str] = []

    def flush() -> None:
        text = "\n".join(buf).strip()
        buf.clear()
        if not text:
            return
        for piece in _split_long(text, max_chars, overlap):
            if len(piece) < min_chars:
                continue
            chunks.append(
                Chunk(
                    text=piece,
                    source=src,
                    heading_path=list(heading_path),
                    meta={**meta, "chunk_index": len(chunks)},
                )
            )

    for line in body.splitlines():
        m = HEADING_RE.match(line)
        if m:  # 遇到标题：当前块收口，更新层级路径
            flush()
            level = len(m.group(1))
            heading_path = heading_path[: level - 1] + [m.group(2)]
        else:
            buf.append(line)
    flush()
    return chunks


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


def load_corpus(root: str | Path, pattern: str = "**/*.md") -> list[Chunk]:
    """加载整个语料目录，返回按文件顺序拼接的 Chunk 列表。"""
    root = Path(root)
    chunks: list[Chunk] = []
    for file in sorted(root.glob(pattern)):
        chunks.extend(chunk_markdown(file, source=file.relative_to(root).as_posix()))
    return chunks
