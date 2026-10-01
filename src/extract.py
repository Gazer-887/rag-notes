"""知识层抽取管线：日记 → LLM 抽候选条目 → `notes/inbox/`（draft）。

依据 `PLAN/数据预处理与组织方案-双层知识库.md` §五 与 `NOTEBOOK/decisions/005`。

## 核心原则

**LLM 只产候选，权威性由人工审核背书。** 模型不得直接产出 stable 条目 ——
抽取必然引入失真风险，所以条目必须经用户审核才进 `Oh_My_RAG/` 成品库。

## 分片策略

按 **H2 节**分片（含其下的 H3），每片带上 H1 篇章名与日期作上下文。
理由：本机 6 GB 显存 ⇒ Ollama 默认 `num_ctx=4096`，整篇日记（最长 122 KB）远超上限。

## prompt 纪律（写死在脚本里，见 SYSTEM_PROMPT）

只抽可独立成立的 / 宁缺毋滥 / 必给原文定位 / 不得编造 / 给 related 建议。

用法：
    python src/extract.py notes/snapshot-2026-10-01/diary-26.09.09.md --dry-run
    python src/extract.py notes/snapshot-2026-10-01/diary-26.09.09.md
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

from llm import DEFAULT_MODEL, DEFAULT_NUM_CTX, OllamaChat

HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")

MAX_SECTION_CHARS = 3500        # 单片上限，超出截断（2B 模型上下文有限）

SYSTEM_PROMPT = """你是知识抽取器。输入是一段学习日记（某一天的某个小节），输出是**可独立成立的知识条目**。

## 抽取纪律（硬约束）

1. **只抽可独立成立的**：条目脱离原文也必须读得懂。问自己「没看过这篇日记的人能懂吗？」
2. **宁缺毋滥**：日记里大量内容是过程流水（今天做了什么、改了哪个文件、提交号是多少），**不构成条目**。宁可少抽，不可滥抽。
3. **每条必须给原文定位**（节名），供人工回查。
4. **不得编造**原文没有的内容。拿不准就标 `needs_review: true`，不要猜。
5. 给 `related` 建议：这条知识和哪些**其他**条目相关（没有就留空数组）。

## 什么算条目

该抽：概念（「假绿灯是什么」）/ 方法（「如何验证断言可信」）/ 教训（「边界断言不能扩大打击面」）/ 工具（「用 CDP 做真实点击验证」）/ 决策（「为什么选不删只挪指针」）。

**不该抽 —— 判断标准只有一条**：凡是描述「**这一次**发生了什么」的，都不是知识；只有能脱离这一次、迁移到别的场合的，才是。

具体来说，以下类别一律不要：

- 项目名 / 产品名 / 版本号 / 提交号 / 文件路径
- 进度记录（「今天做了 X」「修复了 Y 这个 bug」「覆盖率从 A 提到 B」）
- 只对本项目成立的配置与约定（配色方案、目录名、排期、命名规范）
- 数字型的结果快照（耗时多少秒、占用多少 MB）
- 情绪与闲聊
- 原文没讲清的半成品想法

**自检三问（每条候选都要过一遍）**：
1. 这条**换一个项目**还成立吗？（只对本项目成立 → 不抽）
2. 这条**脱离这段日记**还读得懂吗？
3. 这是**「知识」**还是**「今天干了什么」**？

三问有任一不过，就删掉这条。**少抽不扣分，抽错会污染知识库。**

## 输出格式

**只输出 JSON 数组**，不要任何解释文字、不要 markdown 代码围栏。

[
  {
    "title": "条目标题（简短名词短语，不用标点）",
    "type": "概念 | 方法 | 教训 | 工具 | 决策",
    "tags": ["2-4 个分类标签"],
    "related": ["关联条目标题"],
    "definition": "一句定义（自含，脱离原文也能读懂，40-120 字）",
    "body": "展开说明（可选：方法步骤 / 对比 / 适用边界；没有就给空字符串）",
    "source_section": "原文所在的节名",
    "needs_review": false
  }
]

若这一段**没有任何可抽的知识**，输出空数组 `[]`。这是完全正常的答案，**不要为了凑数硬抽**。"""


@dataclass
class Section:
    """一个 H2 分片（含其下 H3）。"""
    chapter: str            # H1 篇章名
    heading: str            # H2 节名
    date: str               # 块级日期
    text: str
    truncated: bool = False
    subsections: list[str] = field(default_factory=list)


def split_sections(path: str | Path) -> list[Section]:
    """把一篇日记按 H2 切成若干分片（H1 作篇章上下文，H3 归入所属 H2）。"""
    from ingest import parse_date

    path = Path(path)
    raw = path.read_text(encoding="utf-8")
    file_date = parse_date(path.name)

    sections: list[Section] = []
    chapter, chapter_date = "", None
    heading, buf, subs = None, [], []

    def flush():
        nonlocal buf, subs
        if heading is None:
            buf, subs = [], []
            return
        text = "\n".join(buf).strip()
        if text:
            cut = len(text) > MAX_SECTION_CHARS
            sections.append(Section(chapter, heading, chapter_date or file_date or "",
                                    text[:MAX_SECTION_CHARS], cut, list(subs)))
        buf, subs = [], []

    for line in raw.splitlines():
        m = HEADING_RE.match(line)
        if m:
            level, title = len(m.group(1)), m.group(2)
            if level == 1:
                flush()
                chapter, chapter_date = title, parse_date(title, default_year=2026) or chapter_date
                heading = None
                continue
            if level == 2:
                flush()
                heading = title
                continue
            if level == 3:
                subs.append(title)
        if heading is not None or chapter:
            buf.append(line)
    flush()
    return [s for s in sections if s.text]


def build_user_prompt(sec: Section) -> str:
    head = f"【篇章】{sec.chapter}\n【节】{sec.heading}\n【日期】{sec.date}\n"
    if sec.subsections:
        head += f"【小节】{' / '.join(sec.subsections[:12])}\n"
    tail = "\n\n（注意：本节内容过长已截断）" if sec.truncated else ""
    return f"{head}\n---\n\n{sec.text}{tail}"


def parse_candidates(raw: str) -> list[dict]:
    """从模型输出里抠出 JSON 数组（容忍代码围栏与前后废话）。"""
    text = raw.strip()
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    if fence:
        text = fence.group(1).strip()
    start, end = text.find("["), text.rfind("]")
    if start == -1 or end == -1:
        return []
    try:
        data = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return []
    return [d for d in data if isinstance(d, dict) and d.get("title")]


def extract_section(sec: Section, chat: OllamaChat) -> list[dict]:
    """调 LLM 抽候选。

    ⚠️ 必须走 **Ollama 原生 API + `think=False`** —— 见 `llm.py` 顶部实测说明：
    兼容层不认 `num_ctx`/`think`，而 qwen3.5 的思考过程会吃光输出预算导致正文为空。
    """
    return parse_candidates(chat.chat(SYSTEM_PROMPT, build_user_prompt(sec)))


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = sum(x * x for x in a) ** 0.5
    nb = sum(y * y for y in b) ** 0.5
    return dot / (na * nb) if na and nb else 0.0


def dedupe_pairs(pairs: list[tuple], embedder, threshold: float = 0.92) -> list[tuple]:
    """**跨分片 / 跨文件全局去重**：按 `title + definition` 的向量相似度归并。

    实测痛点：同一个知识点分散在不同 H2 节时会被重复抽出 ——
    如「Agent 认知模型：点菜与厨房分离」与「Agent 的本质是决策而非执行」实为同源。

    保留策略：**信息量更大的一条**（`definition` 更长者胜）。因为分片截断可能让
    先出现的那条残缺，而长的那条通常更完整。

    `pairs` 元素为 `(candidate, section, source_file)`。
    """
    if len(pairs) <= 1:
        return pairs
    texts = [f"{c.get('title', '')}。{c.get('definition', '')}" for c, _, _ in pairs]
    vecs = embedder.embed_documents(texts)
    order = sorted(range(len(pairs)), key=lambda i: -len(pairs[i][0].get("definition") or ""))
    kept: list[int] = []
    for i in order:
        if not any(_cosine(vecs[i], vecs[j]) >= threshold for j in kept):
            kept.append(i)
    return [pairs[i] for i in sorted(kept)]


def render_entry(c: dict, sec: Section, source_file: str) -> str:
    """把候选渲染成 Obsidian 条目（draft）。schema 见方案 §四。"""
    tags = "[" + ", ".join(c.get("tags") or []) + "]"
    related = "[" + ", ".join(c.get("related") or []) + "]"
    body = (c.get("body") or "").strip()
    lines = [
        "---",
        f"title: {c['title']}",
        f"type: {c.get('type', '概念')}",
        f"tags: {tags}",
        f"related: {related}",
        "source_loc:",
        f"  file: {source_file}",
        f"  chapter: {sec.chapter}",
        f"  section: {sec.heading}",
        f"  date: {sec.date}",
        "created: 2026-10-01",
        f"verified: {sec.date}",
        "status: draft",
        "superseded_by:",
        "aliases: []",
    ]
    if c.get("needs_review"):
        lines.append("needs_review: true")
    lines += ["---", (c.get("definition") or "").strip(), ""]
    if body:
        lines += [body, ""]
    lines += [f"（源：`{source_file}` · {sec.chapter} · {sec.heading}）", ""]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description="知识层抽取管线（LLM 只产候选）")
    ap.add_argument("files", nargs="+", help="日记 md 路径")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--num-ctx", type=int, default=DEFAULT_NUM_CTX,
                    help="显式上下文长度（Ollama 按显存默认只给 4096）")
    ap.add_argument("--outbox", default="notes/inbox")
    ap.add_argument("--dry-run", action="store_true", help="只打印，不写文件")
    ap.add_argument("--limit", type=int, default=0, help="只处理前 N 个分片（调试用）")
    ap.add_argument("--no-dedupe", action="store_true", help="关闭全局去重")
    ap.add_argument("--dedupe-threshold", type=float, default=0.92,
                    help="去重相似度阈值（余弦，越大越保守）")
    args = ap.parse_args()

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    chat = OllamaChat(model=args.model, num_ctx=args.num_ctx)
    outbox = Path(args.outbox)
    if not args.dry_run:
        outbox.mkdir(parents=True, exist_ok=True)

    collected: list[tuple] = []          # (candidate, section, source_file)
    total_sections = 0
    for f in args.files:
        secs = split_sections(f)
        if args.limit:
            secs = secs[: args.limit]
        print(f"### {Path(f).name}: {len(secs)} 个分片")
        for i, sec in enumerate(secs, 1):
            total_sections += 1
            try:
                cands = extract_section(sec, chat)
            except Exception as e:                       # noqa: BLE001
                print(f"  [{i}/{len(secs)}] {sec.heading[:28]} → ⚠️ 调用失败: {e}")
                continue
            mark = f"{len(cands)} 条" if cands else "0 条（无知识，正常）"
            print(f"  [{i}/{len(secs)}] {sec.heading[:34]:<36} → {mark}")
            collected.extend((c, sec, Path(f).name) for c in cands)

    raw_n = len(collected)
    if not args.no_dedupe and raw_n > 1:
        from embed import OllamaEmbedder

        collected = dedupe_pairs(collected, OllamaEmbedder(), args.dedupe_threshold)
    dropped = raw_n - len(collected)
    print(f"\n抽取 {raw_n} 条" + (f" → 全局去重 -{dropped} → **{len(collected)} 条**"
                                  if dropped else "（无需去重）"))

    for c, sec, fname in collected:
        if args.dry_run:
            print(f"  [{c.get('type')}] {c['title']}")
        else:
            safe = re.sub(r'[\\/:*?"<>|]', "_", c["title"])[:80]
            (outbox / f"{safe}.md").write_text(render_entry(c, sec, fname), encoding="utf-8")

    print(f"合计：{total_sections} 个分片 → {len(collected)} 条候选"
          + ("（dry-run，未落盘）" if args.dry_run else f" → {outbox}/"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
