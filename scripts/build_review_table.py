"""把 notes/inbox/候选清单-*.md 解析成带全局 ID 的结构化总表，供多轮人工（子代理）审核比对。

## 为什么要这一步

候选清单是给人读的 Markdown，**没有稳定的行标识**。多轮审核要回答
「这一条上一轮判了什么、这一轮改没改」，就必须先给每条一个**不会变的主键**。

⇒ 这里生成 `候选总表.jsonl`：每条一行 JSON，主键 `id` = `<篇>#<篇内序号>`（如 `09.12#042`）。
各轮子代理只输出 `id + 裁决 + 理由`，比对与汇总全部脚本化，不靠肉眼。

## 用法

    python scripts/build_review_table.py                 # 生成总表 + 批次文本
    python scripts/build_review_table.py --batch-size 280

输出：
- `notes/review/候选总表.jsonl`  1367 行，权威数据源
- `notes/review/batchN.md`        给子代理读的精简文本（按批切分，条数均衡）
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INBOX = ROOT / "notes" / "inbox"
REVIEW = ROOT / "notes" / "review"

ITEM_RE = re.compile(r"^-\s*\[ \]\s*\*\*(.+?)\*\*(.*)$")
QUOTE_RE = re.compile(r"^\s*>\s*(.*)$")
SEC_RE = re.compile(r"^##\s+(.*)$")
WARN_RE = re.compile(r"贴合度\s*(\d+)%")


def parse_file(path: Path) -> list[dict]:
    """解析一篇候选清单 → 若干条记录（带篇、节、类型、句、贴合度）。"""
    doc = path.name.replace("候选清单-diary-", "").replace(".md", "")
    out: list[dict] = []
    section = ""
    pending: dict | None = None
    n = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        m = SEC_RE.match(line)
        if m:
            section = m.group(1).strip()
            continue
        m = ITEM_RE.match(line)
        if m:
            n += 1
            typ = m.group(1).strip()
            w = WARN_RE.search(m.group(2))
            pending = {
                "id": f"{doc}#{n:03d}",
                "doc": doc,
                "section": section,
                "type": typ,
                "quote": "",
                "similarity": int(w.group(1)) if w else None,  # None = 逐字命中(100)
            }
            out.append(pending)
            continue
        m = QUOTE_RE.match(line)
        if m and pending is not None and not pending["quote"]:
            pending["quote"] = m.group(1).strip()
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch-size", type=int, default=280, help="每批目标条数")
    args = ap.parse_args()

    rows: list[dict] = []
    for f in sorted(INBOX.glob("候选清单-*.md")):
        rows.extend(parse_file(f))

    REVIEW.mkdir(parents=True, exist_ok=True)
    with (REVIEW / "候选总表.jsonl").open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 按**篇**成批（一篇不拆两批，保证子代理能看见同一篇的上下文），条数尽量均衡
    by_doc: dict[str, list[dict]] = {}
    for r in rows:
        by_doc.setdefault(r["doc"], []).append(r)
    docs = sorted(by_doc, key=lambda d: -len(by_doc[d]))

    batches: list[list[str]] = []
    cur, cur_n = [], 0
    for d in docs:
        if cur and cur_n + len(by_doc[d]) > args.batch_size:
            batches.append(cur)
            cur, cur_n = [], 0
        cur.append(d)
        cur_n += len(by_doc[d])
    if cur:
        # 尾巴太小就并回上一批 —— 单独开一个子代理审十来条不划算
        if batches and len(cur) == 1 and sum(len(by_doc[d]) for d in cur) < args.batch_size * 0.2:
            batches[-1].extend(cur)
        else:
            batches.append(cur)

    for i, bd in enumerate(batches, 1):
        lines = [f"# 审核批次 B{i}", "", f"本批含 {len(bd)} 篇 / "
                 f"{sum(len(by_doc[d]) for d in bd)} 条：{', '.join(bd)}", ""]
        for d in bd:
            lines.append(f"\n---\n\n## {d}\n")
            for r in by_doc[d]:
                sim = "逐字" if r["similarity"] is None else f"{r['similarity']}%"
                lines.append(f"- `{r['id']}` [{r['type']}｜贴合 {sim}] {r['quote']}")
        (REVIEW / f"batch{i}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"总表 {len(rows)} 条 → notes/review/候选总表.jsonl")
    for i, bd in enumerate(batches, 1):
        print(f"  batch{i}.md: {len(bd)} 篇 / {sum(len(by_doc[d]) for d in bd)} 条 — {', '.join(bd)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
