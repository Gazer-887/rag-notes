"""多轮审核结果比对与汇总。

## 为什么需要它

多轮审核的价值在于**分歧**：两轮都判 `留` 的可以放心收下；一轮留一轮删的必须有人定夺。
靠肉眼比对 1367 条 × N 轮不现实，全部脚本化。

## 裁决合并规则

| 轮 1 | 轮 2 | 合并 | 说明 |
|---|---|---|---|
| 留 | 留 | **强留** | 两轮独立一致，直接收下 |
| 留/疑 | 疑/留 | **弱留** | 至少一轮认为可留，进保留集但标注 |
| 疑 | 疑 | **疑** | 两轮都拿不准 → 争议池 |
| 删 | 删 | **删** | 两轮一致，丢弃 |
| 留/疑 vs 删 | | **争议** | 分歧最大，必须仲裁 |

## 用法

    python scripts/review_tally.py                 # 比对所有 轮*-B*.md
    python scripts/review_tally.py --out 汇总.md
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REVIEW = ROOT / "notes" / "review"

# ⚠️ 不写死某个带日期的快照目录：换一批语料就得改代码，仓库里还会留着
#    某个具体日期（那是私人痕迹，不是配置）。改成自动发现。
def _resolve_snapshot() -> Path:
    cands = sorted((p for p in (ROOT / "notes").glob("snapshot-*") if p.is_dir()),
                   key=lambda p: p.name)
    return cands[-1] if cands else ROOT / "notes" / "snapshot"

SNAPSHOT = _resolve_snapshot()
ROW_RE = re.compile(
    r"^\|\s*([0-9]{2}\.[0-9]{2}\.[0-9]{2}#\d{3})\s*\|\s*(留|删|疑)\s*\|\s*(.*?)\s*\|\s*$"
)

STRONG_KEEP = "强留"
WEAK_KEEP = "弱留"
DISPUTE = "争议"


def load_rounds() -> tuple[dict[str, dict[int, str]], dict[str, dict[int, str]]]:
    """读所有 轮N-Bm.md → ({id: {轮号: 裁决}}, {id: {轮号: 理由}})"""
    verdicts: dict[str, dict[int, str]] = {}
    reasons: dict[str, dict[int, str]] = {}
    # ⚠️ 别写成 轮*-B*.md —— 那会漏掉 轮3-仲裁-A.md（只有 A 会被静默跳过）
    for f in sorted(REVIEW.glob("轮*.md")):
        m = re.match(r"轮(\d+)-(.+)\.md", f.name)   # 轮1-B1 / 轮3-仲裁-A 都收
        if not m:
            continue
        rnd = int(m.group(1))
        for line in f.read_text(encoding="utf-8").splitlines():
            g = ROW_RE.match(line)
            if g:
                verdicts.setdefault(g.group(1), {})[rnd] = g.group(2)
                reasons.setdefault(g.group(1), {})[rnd] = g.group(3)
    return verdicts, reasons


_CTX_CACHE: dict[str, list[str]] = {}


def context_of(doc: str, quote: str, span: int = 3) -> str:
    """从原始日记里取该句附近的原文 —— 半句碎片脱离上下文根本判不了。"""
    if doc not in _CTX_CACHE:
        p = SNAPSHOT / f"diary-{doc}.md"
        _CTX_CACHE[doc] = p.read_text(encoding="utf-8").splitlines() if p.exists() else []
    lines = _CTX_CACHE[doc]
    key = re.sub(r"\s+", "", quote)[:12]
    for i, ln in enumerate(lines):
        if key and key in re.sub(r"\s+", "", ln):
            lo, hi = max(0, i - span), min(len(lines), i + span + 1)
            return " ⏎ ".join(x.strip() for x in lines[lo:hi] if x.strip())
    return ""


def merge(v1: str | None, v2: str | None) -> str:
    if v1 is None or v2 is None:
        return "缺审"
    # ⚠️ 两轮相同时 {v1, v2} 只有 1 个元素，不能直接解包
    if v1 == v2:
        return {"留": STRONG_KEEP, "删": "删", "疑": "疑"}[v1]
    if {v1, v2} == {"留", "疑"}:
        return WEAK_KEEP
    return DISPUTE                  # {留,删} 或 {疑,删}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None, help="汇总报告路径（默认只打印）")
    args = ap.parse_args()

    rows = [json.loads(l) for l in (REVIEW / "候选总表.jsonl").read_text(encoding="utf-8").splitlines()]
    by_id = {r["id"]: r for r in rows}
    table, reasons = load_rounds()

    missing = [i for i in by_id if i not in table]
    short = {i: v for i, v in table.items() if len(v) < 2}

    merged = {i: merge(v.get(1), v.get(2)) for i, v in table.items()}

    # 轮 3 = 仲裁，只对争议项生效，**直接覆盖**（仲裁不再产出「疑」）
    arb = {i: v[3] for i, v in table.items() if 3 in v}
    for i, v in arb.items():
        merged[i] = STRONG_KEEP if v == "留" else "删"
    if arb:
        print(f"轮 3 仲裁已覆盖 {len(arb)} 条争议项")
    tally: dict[str, int] = {}
    for m in merged.values():
        tally[m] = tally.get(m, 0) + 1

    print(f"总表 {len(rows)} 条 | 已审 {len(table)} 条 | 未审 {len(missing)} 条 | "
          f"只被审一轮 {len(short)} 条")
    for k in (STRONG_KEEP, WEAK_KEEP, "疑", "删", DISPUTE, "缺审"):
        if tally.get(k):
            print(f"  {k:<4} {tally[k]:>5} 条  ({tally[k] / max(len(table), 1):.1%})")

    # 争议集：分歧项 + 两轮都拿不准的
    disputes = [(i, v) for i, v in merged.items() if v in (DISPUTE, "疑")]
    with (REVIEW / "争议集.md").open("w", encoding="utf-8") as fh:
        fh.write("# 争议集（待轮 3 仲裁）\n\n")
        fh.write(f"共 {len(disputes)} 条：两轮裁决冲突，或两轮都判「疑」。\n\n")
        fh.write("## 裁什么\n\n每条给出**终裁**：`留` 或 `删`（不再产出「疑」——仲裁轮必须定夺）。\n")
        fh.write("仲裁时请重点看「原文上下文」列：很多条目孤立看是碎片，放回原文才发现主语在上一段。\n\n")
        fh.write("| ID | 轮1 | 轮2 | 类型 | 候选句 | 轮1理由 | 轮2理由 | 原文上下文 |\n")
        fh.write("|---|---|---|---|---|---|---|---|\n")
        for i, v in sorted(disputes):
            r = by_id.get(i, {})
            cell = lambda s: (s or "").replace("|", "／").replace("\n", " ")  # noqa: E731
            q = cell(r.get("quote"))
            ctx = cell(context_of(r.get("doc", ""), r.get("quote", "")))
            if len(q) > 60:
                q = q[:60] + "…"
            if len(ctx) > 160:
                ctx = ctx[:160] + "…"
            fh.write(f"| {i} | {table[i].get(1, '-')} | {table[i].get(2, '-')} | "
                     f"{r.get('type', '')} | {q} | {cell(reasons[i].get(1))} | "
                     f"{cell(reasons[i].get(2))} | {ctx} |\n")

    # 保留集（供轮 4 归并 / 轮 5 抽检）
    keeps = [i for i, v in merged.items() if v in (STRONG_KEEP, WEAK_KEEP)]
    with (REVIEW / "保留集.jsonl").open("w", encoding="utf-8") as fh:
        for i in sorted(keeps):
            r = dict(by_id[i])
            r["verdict"] = merged[i]
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"\n→ 争议集 {len(disputes)} 条；保留集 {len(keeps)} 条")

    if args.out:
        Path(args.out).write_text(
            f"# 多轮审核汇总\n\n总表 {len(rows)} / 已审 {len(table)} / 未审 {len(missing)}\n\n"
            + "\n".join(f"- {k}: {v}" for k, v in sorted(tally.items()))
            + f"\n\n争议 {len(disputes)} 条 · 保留 {len(keeps)} 条\n",
            encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
