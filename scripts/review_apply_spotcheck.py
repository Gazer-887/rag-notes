"""轮 5 收口：把抽检判删的条目从最终条目集剔除。

抽检是**按比例抽样**（200/801，seed 可复现）。抽中的判删直接剔除；
未抽中的按同一误留率外推存在残余噪声 —— 这一点**必须如实记录**，不能假装 801 条都干净。

用法：python scripts/review_apply_spotcheck.py
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REVIEW = ROOT / "notes" / "review"
ROW_RE = re.compile(r"^\|\s*(\d{2}\.\d{2}\.\d{2}#\d{3})\s*\|\s*(留|删)\s*\|")


def load_drops() -> dict[str, str]:
    drops: dict[str, str] = {}
    for f in sorted(REVIEW.glob("轮5-抽检-*.md")):
        for line in f.read_text(encoding="utf-8").splitlines():
            g = ROW_RE.match(line)
            if g and g.group(2) == "删":
                drops[g.group(1)] = line
    return drops


def main() -> int:
    drops = load_drops()
    src = REVIEW / "最终条目集.jsonl"
    rows = [json.loads(l) for l in src.read_text(encoding="utf-8").splitlines()]
    kept = [r for r in rows if r["id"] not in drops]

    out = REVIEW / "最终条目集-质检后.jsonl"
    with out.open("w", encoding="utf-8") as fh:
        for r in kept:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    rate = len(drops) / 200
    print(f"抽检判删 {len(drops)} 条 → 最终条目集 {len(rows)} → {len(kept)} 条")
    print(f"抽样误留率 {rate:.1%}（200/801 抽样）"
          f" ⇒ 未抽中的 {len(kept)} 条里预计仍有约 {round(len(kept) * rate)} 条同类噪声")
    by_doc: dict[str, int] = {}
    for r in kept:
        by_doc[r["doc"]] = by_doc.get(r["doc"], 0) + 1
    print("按篇保留数：" + " ".join(f"{d}:{n}" for d, n in sorted(by_doc.items())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
