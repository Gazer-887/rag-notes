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

# 半人工模式：模型只「划重点」，正文由人工写。
# 依据 `PLAN/数据预处理与组织方案-双层知识库.md` §五 步骤 A 的预留分支 ——
# 实测 2B「写条目」会滥抽 20~30%（`problem/004`），但「划重点」是它能力范围内的事。
HALF_PROMPT = """你是知识标记器。输入是一段学习日记，任务是**标出其中含有可迁移知识的句子**。

## 你的唯一动作：引用原文

**不要概括、不要改写、不要解释、不要补全。** 直接**逐字复制**原文中那些
「脱离这篇日记仍然成立」的句子。

## 判据（只需判断一件事）

这句话**换一个项目、换一个人**还成立吗？

- 成立 → 引用它
- 只是在说「这一次发生了什么」→ 不要它

**不要引用**：项目名 / 版本号 / 提交号 / 文件路径、进度记录（「今天做了 X」）、
只对本项目成立的配置（配色、目录名、排期）、数字快照（耗时几秒、覆盖率百分之几）、情绪与闲聊。

## 输出格式

每条候选**一行**，格式固定（**不要 JSON、不要编号、不要空行、不要任何解释**）：

[类型] 句子

- `类型` 只能是：概念 / 方法 / 教训 / 工具 / 决策
- `类型` **必须用方括号包住**（`[概念]`），**`[` 和 `]` 一个都不能省**
  ⚠️ 实测 4B 会**随机丢掉方括号**，只写 `概念 句子` —— 那样解析器虽已做容忍，
  但丢括号的批次里更容易混入格式跑偏的行，故此处仍然强调
- `句子` 换成**你从输入里找到的那句话**，必须与原文完全一致 —— 含标点、含引号。
  **原文用什么引号就照抄什么引号**，不许换成别的引号（这是后续校验的依据）
- 若这一段没有任何可迁移的知识，**什么都不要输出**（空响应即可）

> ⚠️ **本节刻意不含任何示例句。** 实测给示例会出事：模型会把示例**原样抄进输出**，
> 当作「从原文找到的句子」（首跑就混进两条根本不属于该篇的句子）。
> 示例与真实输入混在一起，**比没有示例更糟**。

> ⚠️ **为什么不用 JSON**：实测模型在引用里把原文的单引号换成双引号，
> 直接撑爆 JSON 字符串边界，整批解析失败（表现为「0 条」）。一行一条格式对
> 小模型友好得多 —— 它只要抄一行，不用管转义。

## 宁缺毋滥

**少标不扣分，标错会污染知识库。** 宁可只标 1 条，也不要凑 5 条。"""

_POINT_RE = re.compile(
    r"^\s*[-*]?\s*[\[【]?\s*(概念|方法|教训|工具|决策)\s*[\]】]?\s*[：:、,，]?\s*(.+?)\s*$"
)
# ⚠️ 2026-10-02 放宽：方括号设为**可选**。实测 `qwen3.5:4b` 会**时而不带方括号**
#    （同一批里有的片输出 `[概念] …`、有的片输出 `概念 …`），而旧正则要求 `\[类型\]`
#    必带 ⇒ 不带括号的整片被判 **0 点**，且**不报错**，极易误判为「模型什么都没抽出来」。
#    括号丢了只是格式问题，语义还在 —— 解析器该容忍，不该因此丢弃。


def parse_points(raw: str) -> list[dict]:
    """解析半人工模式的「一行一条」输出（绕开 JSON 转义问题，见 HALF_PROMPT 注释）。"""
    out: list[dict] = []
    for line in (raw or "").splitlines():
        m = _POINT_RE.match(line)
        if m:
            out.append({"type": m.group(1), "quote": m.group(2).strip()})
    return out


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


# ---------------------------------------------------------------- 半人工模式

def extract_points(sec: Section, chat: OllamaChat) -> list[dict]:
    """半人工模式：模型只**标出**含可迁移知识的原文句子，不写条目。"""
    return parse_points(chat.chat(HALF_PROMPT, build_user_prompt(sec)))


QUOTE_SIMILARITY_WARN = 0.6      # 低于此贴合度 → 清单里标⚠️，提示优先核对


def dedupe_scored(pairs: list[tuple], embedder, threshold: float = 0.92) -> list[tuple]:
    """半人工模式的去重（按 `quote` 向量相似度归并，保留更长的一条）。

    ⚠️ 2026-10-02 补：`run_half` **此前根本没接去重** —— `--no-dedupe`
    / `--dedupe-threshold` 两个参数只对 `auto` 模式生效，半人工产出的清单里
    **逐字相同的句子都原样留着**（实测 09.09 同节内出现两次「全能靠生态不靠自研」）。
    `dedupe_pairs` 依赖 `title`/`definition` 字段，半人工只有 `quote`，故另写一份。
    """
    if len(pairs) <= 1:
        return pairs
    seen: set[str] = set()
    uniq: list[tuple] = []
    for p in pairs:                                   # 先做零成本的字面去重
        key = re.sub(r"\s+", "", p[0]["quote"])
        if key in seen:
            continue
        seen.add(key)
        uniq.append(p)
    if len(uniq) <= 1:
        return uniq
    vecs = embedder.embed_documents([p[0]["quote"] for p in uniq])
    order = sorted(range(len(uniq)), key=lambda i: -len(uniq[i][0]["quote"]))
    kept: list[int] = []
    for i in order:
        if not any(_cosine(vecs[i], vecs[j]) >= threshold for j in kept):
            kept.append(i)
    return [uniq[i] for i in sorted(kept)]


def quote_similarity(quote: str, source_text: str) -> float:
    """引用与原文的贴合度 0~1（1.0 = 逐字出现）。

    ⚠️ 实测 2B **做不到逐字引用** —— 它会习惯性概括改写（23 条里只有 2 条逐字命中）。
    故这里不做「真 / 假」硬判定，只给一个**贴合度提示**，供人工优先核对低分的那些。

    仍比 `auto` 模式强：那时连「模型写了什么」都没法与原文对照。
    """
    from difflib import SequenceMatcher

    norm = lambda s: re.sub(r"\s+", "", s)          # noqa: E731
    q, s = norm(quote), norm(source_text)
    if not q:
        return 0.0
    if q in s:
        return 1.0
    m = SequenceMatcher(None, q, s).find_longest_match(0, len(q), 0, len(s))
    return m.size / len(q)


def render_checklist(pairs: list[tuple], source_file: str, model: str) -> str:
    """渲染半人工候选清单（一篇日记一个文件），供人工照单撰写条目。"""
    import datetime

    ok_n = sum(1 for _, _, sc in pairs if sc >= QUOTE_SIMILARITY_WARN)
    lines = [
        f"# 候选清单 · {source_file}",
        "",
        f"> 生成 {datetime.datetime.now():%Y-%m-%d %H:%M} · 模型 `{model}` · **半人工模式**"
        "（模型只标点，条目正文待人工撰写）",
        "> 判据：该句「换个项目还成立」→ 值得建条目；否则划掉。",
        "> ⚠️ 标 `与原文差异较大` 的**未必是错的**（模型会概括改写），但请优先核对。",
        "",
        f"共 **{len(pairs)}** 条候选，其中贴合原文 **{ok_n}** 条。",
        "",
    ]
    cur = None
    for c, sec, sc in pairs:
        if sec.heading != cur:
            cur = sec.heading
            lines += [f"## {cur}", ""]
        flag = "" if sc >= QUOTE_SIMILARITY_WARN else f"　⚠️ 与原文差异较大（贴合度 {sc:.0%}）"
        lines += [f"- [ ] **{c.get('type', '?')}**{flag}", f"  > {c['quote']}", ""]
    if not pairs:
        lines.append("（本篇无候选）")
    return "\n".join(lines)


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


def run_half(args, chat: OllamaChat, outbox: Path) -> int:
    """半人工模式：模型只标点，条目正文人工写。按文件产出一份候选清单。"""
    grand = 0
    for f in args.files:
        secs = split_sections(f)
        if args.limit:
            secs = secs[: args.limit]
        fname = Path(f).name
        print(f"### {fname}: {len(secs)} 个分片")
        pairs: list[tuple] = []
        for i, sec in enumerate(secs, 1):
            try:
                pts = extract_points(sec, chat)
            except Exception as e:                       # noqa: BLE001
                print(f"  [{i}/{len(secs)}] {sec.heading[:28]} → ⚠️ 调用失败: {e}")
                continue
            scored = [(p, quote_similarity(p["quote"], sec.text)) for p in pts]
            low = sum(1 for _, sc in scored if sc < QUOTE_SIMILARITY_WARN)
            mark = (f"{len(pts)} 点" + (f"（{low} 条与原文差异较大）" if low else "")) if pts else "0 点"
            print(f"  [{i}/{len(secs)}] {sec.heading[:34]:<36} → {mark}")
            pairs.extend((p, sec, sc) for p, sc in scored)
        if not args.no_dedupe and pairs:
            try:
                from embed import OllamaEmbedder
                before = len(pairs)
                pairs = dedupe_scored(pairs, OllamaEmbedder(), args.dedupe_threshold)
                if before != len(pairs):
                    print(f"  去重：{before} → {len(pairs)} 条（阈值 {args.dedupe_threshold}）")
            except Exception as e:                    # noqa: BLE001
                print(f"  ⚠️ 去重跳过（embedding 不可用）：{e}")
        grand += len(pairs)
        if args.dry_run:
            for p, _sec, sc in pairs:
                print(f"  {'✅' if sc >= QUOTE_SIMILARITY_WARN else '⚠️'} "
                      f"[{p.get('type')}] {p['quote'][:70]}")
        else:
            (outbox / f"候选清单-{fname}").write_text(
                render_checklist(pairs, fname, args.model), encoding="utf-8")
    print(f"\n合计：{grand} 条候选点"
          + ("（dry-run，未落盘）" if args.dry_run else f" → {outbox}/候选清单-*.md"))
    return 0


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
    ap.add_argument("--mode", choices=["auto", "half"], default="auto",
                    help="auto=模型写完整条目; half=半人工,模型只标点(推荐,见 problem/004)")
    args = ap.parse_args()

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    chat = OllamaChat(model=args.model, num_ctx=args.num_ctx)
    outbox = Path(args.outbox)
    if not args.dry_run:
        outbox.mkdir(parents=True, exist_ok=True)

    if args.mode == "half":
        return run_half(args, chat, outbox)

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
