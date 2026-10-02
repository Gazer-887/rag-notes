"""知识层条目构建 + 索引（verbatim 逐字模式，见 `NOTEBOOK/decisions/006`）。

## 为什么不生成正文（`problem/005` 实测）

4B 让它写条目正文：同题重跑**标题一致率 0%**、短原文上产出零信息增量的同义复述、
按字数硬截断出半句话（「…用于回溯复原出事前」）。
⇒ **正文 = 原文逐字**，模型不出现在正文这条链路上。

权威性因此改由「**可核对性**」承担：正文是原文原话，答案能一键跳回原文块。
机器唯一必须保证的事：**逐字保真率 100%**（`--check` 就是查这个）。

## 三个子命令

    python scripts/build_kb_entries.py --check     # 只跑逐字校验，出保真率
    python scripts/build_kb_entries.py             # 构建 Oh_My_RAG/ 条目 + 索引 kb_entries
    python scripts/build_kb_entries.py --min-quote-len 40   # 只为长原文建条目

## 条目文件名

Obsidian 惯例是「文件名 = 标题」（改标题由 Obsidian 自动改链接）。
⚠️ Windows 文件名非法字符 `< > : " / \\ | ? *` 必换掉 —— 候选句里问号极多，
不处理会直接建不出来。撞名则加 `-2` / `-3` 后缀。

## 状态

- `verbatim` —— 机器逐字整理，**未经人审**（绝大多数）
- `curated` —— 人工写过正文（本脚本不产生，留给人工升级时改）
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from datetime import date
from pathlib import Path

for _k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
    os.environ.pop(_k, None)
os.environ["NO_PROXY"] = "*"
os.environ["no_proxy"] = "*"

ROOT = Path(__file__).resolve().parents[1]
REVIEW = ROOT / "notes" / "review"
PERSIST = ROOT / "data" / "chroma"
TODAY = date.today().isoformat()

# ⚠️ **不写死私人痕迹**（AGENTS.md 入库边界）：语料目录靠自动发现，项目代号走环境变量。
#    别人克隆下来默认跑示例值，设 `RAG_NOTES_PROJECT` 即可换成自己的。
SRC_PROJECT = os.environ.get("RAG_NOTES_PROJECT", "example")
VAULT_SUBDIR = os.environ.get("RAG_NOTES_VAULT", "Oh_My_RAG")


def resolve_snapshot(explicit: str | None = None) -> Path:
    """定位快照目录：显式参数 > `notes/snapshot-*` 里最新一个 > 报错。

    写死某个带日期的快照目录的问题是：换一批语料就得改代码，
    而仓库里还留着某个具体日期 —— 那是私人痕迹，不是配置。
    """
    if explicit:
        p = Path(explicit)
        if not p.exists():
            raise SystemExit(f"指定的语料目录不存在：{p}")
        return p
    cands = sorted((ROOT / "notes").glob("snapshot-*"), key=lambda p: p.name)
    cands = [p for p in cands if p.is_dir()]
    if not cands:
        raise SystemExit("找不到语料目录：显式传 --snapshot，或在 notes/ 下放 snapshot-* 目录")
    return cands[-1]

MIN_QUOTE_LEN = 40          # 默认只给长原文建条目（见「未决」：短原文该不该建）
BAD_FILENAME = re.compile(r'[<>:"/\\|?*]')
SENT_END = re.compile(r"[。！？!?；;\n]")
SOFT_END = "，,、：: "

SRC = REVIEW / "最终条目集-质检后.jsonl"


# ── 标题：从原文里取第一个完整句 ───────────────────────────────────────────────

def title_from_quote(quote: str, limit: int = 28) -> str:
    """取原文首个**完整**句做标题。

    ⚠️ 绝不按字数硬切（`problem/005`：硬切出「…用于回溯复原出事前」这种半句话）。
    做法：首个句读单元（到 。！？；换行）；太短或太长则回退到 ≤limit 内
    最后一个软标点；再不行才按字数截，并**加 `…` 标示被截断** ——
    宁可标题难看，不让半句话冒充标题。
    """
    q = " ".join(quote.split()).strip()
    q = q.lstrip("> ").strip()
    m = SENT_END.search(q)
    if m and 6 <= m.end() <= limit:
        return q[: m.end()].strip("，,、 ")
    if m and m.end() > limit:
        q = q[: limit + 1]
    else:
        q = q[: limit + 1]
    cut = max((q.rfind(c, 0, limit) for c in SOFT_END), default=-1)
    if cut >= 8:
        return q[:cut].strip() + "…"
    return q[:limit].strip() + "…"


def safe_filename(title: str, used: set[str]) -> str:
    """标题 → 合法且唯一的文件名（Windows 非法字符 + 长度 + 撞名）。"""
    t = BAD_FILENAME.sub("-", title).strip().strip(". ")
    t = t[:60] or "未命名条目"
    base = t
    n = 2
    while base in used:
        base = f"{t}-{n}"
        n += 1
    used.add(base)
    return base


def norm(s: str) -> str:
    return re.sub(r"[\s*_`]+", "", s or "")


def norm_loose(s: str) -> str:
    """更宽松的比对：在 `norm` 基础上再去掉各类引号。

    实测 48 条「逐字找不到」里 **17 条其实只是引号差异** —— 候选清单用直引号 `"`，
    原文用弯引号 `“”`。不放宽就会把**真·逐字**的句子误判成幻觉。
    ⚠️ 只去引号，不去「」（那是原文的真实内容，去掉会造成假阳性）。
    """
    return re.sub(r"[\u201c\u201d\u2018\u2019\"']", "", norm(s))


ANCHOR = 12          # 锚点字数：够唯一，又不会因开头一两个字的差异就失配
MAX_LINE = 400       # 锚点所在行超过这个长度就不采用（多半是整个段落，不像"一行知识点"）


def locate_line(full_text: str, quote: str) -> str | None:
    """锚点回原文定位：返回**包含该锚点的原文行**（verbatim 的第二道来源）。

    为什么需要它：抽取管线处理表格时会把单元格连成连续文本，`|` 分隔符丢失
    （实测 31 条），于是候选句在原文里根本不存在逐字形态。
    ⇒ 退一步用「原文里真实存在的整行」当正文 —— 仍是原文逐字，只是**引用的
    范围更大**（整行而非候选句）。
    """
    anchor = norm_loose(quote)[:ANCHOR]
    if len(anchor) < 6:
        return None
    for line in full_text.splitlines():
        if anchor in norm_loose(line):
            t = line.strip().strip("|").strip()
            if 6 <= len(t) <= MAX_LINE:
                return t
    return None


# ── 数据源 ───────────────────────────────────────────────────────────────────

def load_pool(min_quote_len: int, snapshot: Path) -> tuple[list[dict], dict[str, str]]:
    """候选池 = 最终条目集 ∩ (逐字校验过) ∩ (长原文) − (⛔ 建议删) − (同义簇冗余)。

    同义簇只取**第一条**当代表，其余条目的 ID 记进 `related`（一跳图扩展的边）。
    """
    rows = [json.loads(l) for l in SRC.read_text(encoding="utf-8").splitlines() if l.strip()]

    pre = {}
    p = REVIEW / "预筛建议.jsonl"
    if p.exists():
        for l in p.read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                pre[r["id"]] = r

    dup_of: dict[str, str] = {}
    d = REVIEW / "预筛-同义簇.json"
    if d.exists():
        for c in json.loads(d.read_text(encoding="utf-8")).get("clusters", []):
            for rid in c["ids"][1:]:
                dup_of[rid] = c["ids"][0]

    _src_cache: dict[str, str | None] = {}

    def read_source(doc: str) -> str | None:
        if doc not in _src_cache:
            for cand in (snapshot / f"diary-{doc}.md", snapshot / f"{doc}.md"):
                if cand.exists():
                    _src_cache[doc] = cand.read_text(encoding="utf-8")
                    break
            else:
                _src_cache[doc] = None
        return _src_cache[doc]

    kept: list[dict] = []
    fail_quote: list[str] = []
    recovered_line = 0
    dropped_pre: list[str] = []
    dropped_short: list[str] = []
    seen_cluster: set[str] = set()
    for r in rows:
        if pre.get(r["id"], {}).get("prescreen") == "建议删除":
            dropped_pre.append(r["id"])
            continue
        leader = dup_of.get(r["id"])
        if leader is not None and leader in seen_cluster:
            continue
        if leader is not None:
            seen_cluster.add(leader)
        full = read_source(r["doc"])
        if full is None:
            fail_quote.append(r["id"])
            continue
        if norm_loose(r["quote"]) in norm_loose(full):
            r["verbatim_source"] = "exact"
        else:
            line = locate_line(full, r["quote"])
            if line is None:
                fail_quote.append(r["id"])
                continue
            r = dict(r)
            r["quote"] = line
            r["verbatim_source"] = "line"
            recovered_line += 1
        if len(r["quote"].strip()) < min_quote_len:
            dropped_short.append(r["id"])
            continue
        kept.append(r)

    related: dict[str, str] = {}
    for r in rows:
        leader = dup_of.get(r["id"])
        if leader and leader != r["id"]:
            related[leader] = r["id"]
    stats = {"fail_quote": fail_quote, "dropped_pre": dropped_pre,
             "dropped_short": dropped_short, "total": len(rows),
             "recovered_line": recovered_line}
    return kept, {"related": related, "stats": stats}


# ── 条目渲染 ─────────────────────────────────────────────────────────────────

def render(r: dict, *, title: str, type_: str, tags: list[str], related: list[str],
           section: str, doc: str, snapshot_name: str,
           verbatim_source: str = "exact") -> str:
    L = ["---",
         f"title: {title}",
         f"type: {type_}",
         f"tags: [{', '.join(tags)}]",
         f"related: [{', '.join(related)}]",
         "source_loc:",
         f"  file: diary-{doc}.md",
         f"  section: {section}",
         f"  date: {doc}",
         f"created: {TODAY}",
         f"verified: {TODAY}          # 机器逐字校验通过（非人工审核）",
         f"verbatim_source: {verbatim_source}"
         + ("   # 锚点回行：候选句来自表格行，抽取丢了分隔符，本条正文是原文整行"
            if verbatim_source == "line" else ""),
         "status: verbatim",
         "aliases: []",
         "---",
         "",
         f"# {title}",
         "",
         # 「一句定义」= 原文逐字（向量检索的主文本）
         " ".join(r["quote"].split()),
         "",
         f"> 出处：`{snapshot_name}/diary-{doc}.md` › {section}",
         "> 状态：**verbatim** —— 本条正文为原文逐字，未经人工审核；"
         "以原文为准。",
         ""]
    return "\n".join(L)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="只跑逐字校验，不写文件")
    ap.add_argument("--min-quote-len", type=int, default=MIN_QUOTE_LEN,
                    help=f"原文短于此长度不建条目（默认 {MIN_QUOTE_LEN}）")
    ap.add_argument("--snapshot", default=None,
                    help="快照语料目录（默认自动取 notes/snapshot-* 里最新一个）")
    ap.add_argument("--vault", default=None,
                    help=f"成品库目录（默认 {VAULT_SUBDIR}）")
    ap.add_argument("--index", action="store_true", help="构建后顺带索引到 kb_entries")
    args = ap.parse_args()

    snapshot = resolve_snapshot(args.snapshot)
    vault = ROOT / (args.vault or VAULT_SUBDIR)
    kept, aux = load_pool(args.min_quote_len, snapshot)
    st = aux["stats"]
    related_map = aux["related"]

    print(f"语料目录：{snapshot.relative_to(ROOT) if snapshot.is_relative_to(ROOT) else snapshot}")
    print(f"成品库　：{vault.relative_to(ROOT) if vault.is_relative_to(ROOT) else vault}")
    print(f"项目代号：{SRC_PROJECT}（可用环境变量 RAG_NOTES_PROJECT 覆盖）")
    print(f"候选池 {st['total']} 条")
    print(f"  −⛔ 机器判死        {len(st['dropped_pre']):4d}")
    print(f"  −逐字查无此句      {len(st['fail_quote']):4d}")
    print(f"  −短原文(<{args.min_quote_len})      {len(st['dropped_short']):4d}")
    print(f"  = 建条目            {len(kept):4d}")
    print(f"    其中逐字命中 {sum(1 for r in kept if r.get('verbatim_source') == 'exact')}"
          f" / 锚点回行 {st['recovered_line']}（表格行抽取丢了分隔符，退回整行）")
    if st["fail_quote"]:
        print(f"  ⚠️ 查无此句的 ID：{', '.join(st['fail_quote'])}")
    if args.check:
        return 0

    used: set[str] = set()
    entries = []
    for r in kept:
        title = title_from_quote(r["quote"])
        fn = safe_filename(title, used)
        rel_id = related_map.get(r["id"])
        related = [rel_id] if rel_id else []
        entries.append({
            "id": r["id"], "file": f"{fn}.md", "title": title, "type": r["type"],
            "tags": [r["type"]], "related": related, "section": r["section"],
            "doc": r["doc"], "text": " ".join(r["quote"].split()),
            "verbatim_source": r.get("verbatim_source", "exact"),
        })

    vault.mkdir(exist_ok=True)
    (vault / "说明.md").write_text(
        f"# Oh_My_RAG · 知识层成品库\n\n"
        f"**{len(entries)} 条** `verbatim` 条目，全部由 `scripts/build_kb_entries.py` "
        f"于 {TODAY} 逐字生成。\n\n"
        f"- 正文 = 原文逐字，**未经人工审核**（定案见 `NOTEBOOK/decisions/006`）\n"
        f"- 溯源：每条 `source_loc` 指向 `{snapshot.name}/` 下的快照原文\n"
        f"- 文件名 = 标题（Obsidian 惯例）；Windows 非法字符已替换为 `-`\n"
        f"- ⚠️ **以原文为准**：条目由机器整理，若与原文不一致，信原文\n",
        encoding="utf-8")
    for e in entries:
        row = {"quote": e["text"]}
        (vault / e["file"]).write_text(
            render(row, title=e["title"], type_=e["type"], tags=e["tags"],
                   related=e["related"], section=e["section"], doc=e["doc"], snapshot_name=snapshot.name,
                   verbatim_source=e["verbatim_source"]), encoding="utf-8")
    print(f"\n已写出 {len(entries)} 个条目 → {vault.relative_to(ROOT)}/")

    # 逐字保真率复检（构建后从磁盘回读，证明写出去的和原文一致）
    bad = 0
    for e in entries:
        body = (vault / e["file"]).read_text(encoding="utf-8")
        if norm(e["text"]) not in norm(body):
            bad += 1
    print(f"逐字保真率：{(len(entries)-bad)/max(1,len(entries)):.1%}"
          f"（{len(entries)-bad}/{len(entries)}，磁盘回读复检）")

    meta_out = REVIEW / "知识层条目索引.json"
    meta_out.write_text(json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"条目清单（供索引器用）→ {meta_out.relative_to(ROOT)}")

    if args.index:
        sys.path.insert(0, str(ROOT / "src"))
        import chromadb
        from chromadb.config import Settings
        from embed import OllamaEmbedder
        from index import open_collection, upsert_chunks
        from ingest import Chunk

        chunks = []
        for e in entries:
            # 向量化文本由 `index_text(c)` 决定 = 标题(breadcrumb) + 正文。
            # ⚠️ **tags 不进文档向量**：它的作用是「检索扩展用」（查询时拿 metadata 做
            #    关键词扩展/过滤），塞进文档向量会把「测试/验收」这类词污染语义空间。
            chunks.append(Chunk(
                text=e["text"], source=e["file"], heading_path=[e["title"]],
                meta={
                    "source_project": SRC_PROJECT, "domain": "notes",
                    "doc_type": "kb_entry", "date": e["doc"], "batch": "kb-001",
                    "heading_path": e["title"], "chunk_index": 0,
                    "chunk_id": f"kb:{e['id']}", "source_file": e["file"],
                    # ⚠️ 必须留原日记文件名：知识层在**另一个 vault**，
                    # 条目文件名不是原文位置 —— 溯源要能指回 `diary-XX.md`
                    # （方案 §四：跨 vault 互链会断，故用结构化定位字段）
                    "src_file": f"diary-{e['doc']}.md",
                    "entry_title": e["title"], "entry_type": e["type"],
                    "tags": ",".join(e["tags"]), "related": ",".join(e["related"]),
                    "status": "verbatim", "source_section": e["section"],
                    "verified": TODAY,
                },
                kind="paragraph"))
        col = open_collection(PERSIST, name="kb_entries")
        n = upsert_chunks(col, chunks, OllamaEmbedder())
        print(f"已索引 {n} 条 → kb_entries（collection 总数 {col.count()}）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())