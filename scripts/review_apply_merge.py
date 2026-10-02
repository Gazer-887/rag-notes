"""轮 4 收口：把归并结论落到条目集上，产出最终待建条目清单。

输入：`保留集.jsonl`（841 条）+ `轮4-归并-*.md`（子代理确认的簇结论）
输出：`最终条目集.jsonl`（每条含 `merged_from` / `merge_note` 字段）

⚠️ 设计取舍：**只标记不删除**。
被并入的条目从「独立条目」里剔除，但其 ID 记在主条的 `merged_from` 里 ——
将来写条目正文时，被并入的那些原句是**最好的素材**（同一条知识的多种表述）。
直接删掉等于把素材扔了。
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REVIEW = ROOT / "notes" / "review"

ID_RE = re.compile(r"\d{2}\.\d{2}\.\d{2}#\d{3}")
ROW_RE = re.compile(r"^\|\s*(?:簇\s*)?(\d+)\s*\|\s*(.+?)\s*\|\s*(.+?)\s*\|\s*(.+?)\s*\|\s*(.*?)\s*\|\s*$")


def main() -> int:
    rows = {r["id"]: r for r in
            (json.loads(l) for l in (REVIEW / "保留集.jsonl").read_text(encoding="utf-8").splitlines())}

    merged_from: dict[str, list[str]] = {}
    notes: dict[str, str] = {}
    dropped: set[str] = set()
    n_clusters = 0

    for f in sorted(REVIEW.glob("轮4-归并-*.md")):
        for line in f.read_text(encoding="utf-8").splitlines():
            g = ROW_RE.match(line)
            if not g or g.group(1) == "簇":
                continue
            n_clusters += 1
            verdict, main_raw, into_raw, note = g.group(2), g.group(3), g.group(4), g.group(5)
            if "不合并" in verdict:
                continue
            mains = ID_RE.findall(main_raw)
            if not mains:
                continue
            main_id = mains[0]
            intos = [i for i in ID_RE.findall(into_raw) if i != main_id]
            if not intos:
                continue
            merged_from.setdefault(main_id, []).extend(intos)
            dropped.update(intos)
            if note and note.strip() not in ("-", ""):
                notes[main_id] = note.strip().replace("|", "／")

    out = []
    for i, r in rows.items():
        if i in dropped:
            continue
        r = dict(r)
        if i in merged_from:
            r["merged_from"] = sorted(set(merged_from[i]))
        if i in notes:
            r["merge_note"] = notes[i]
        out.append(r)

    with (REVIEW / "最终条目集.jsonl").open("w", encoding="utf-8") as fh:
        for r in out:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"归并簇 {n_clusters} 个 | 并入 {len(dropped)} 条 | "
          f"主条吸收 {len(merged_from)} 条")
    print(f"保留集 {len(rows)} → 最终条目集 {len(out)} 条"
          f"（净减 {len(rows) - len(out)} 条，{1 - len(out) / len(rows):.1%}）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
