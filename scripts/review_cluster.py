"""轮 4 前置：给保留集做机器预聚类，把「疑似同一知识点」挑出来交人工（子代理）确认。

## 为什么不让子代理直接肉眼找重复

841 条两两比对 = 35 万对，人（和 LLM）都做不了，且**必漏**。
但项目自己就有 embedding（qwen3-embedding:0.6b），让它先算一遍相似度，
只把高相似的簇交给子代理确认 —— 机器负责「不漏」，人负责「判对错」。

⚠️ 阈值不能照搬 `extract.py` 里那条 0.92：那里去的是**逐字重复**，
这里是**同义不同表述**（前车之鉴见 `DIARY/专题-RAG.md` §10.5：
相似度对短句判别力有限，0.81 的两条其实无关）。
⇒ 这里用 **0.86** 只做「候选簇」，**是不是真重复由子代理定夺**，机器不做删除。

## 用法

    python scripts/review_cluster.py                 # 默认阈值 0.86
    python scripts/review_cluster.py --threshold 0.80
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REVIEW = ROOT / "notes" / "review"
sys.path.insert(0, str(ROOT / "src"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--threshold", type=float, default=0.86)
    ap.add_argument("--input", default=str(REVIEW / "保留集.jsonl"))
    args = ap.parse_args()

    import numpy as np
    from embed import OllamaEmbedder

    rows = [json.loads(l) for l in Path(args.input).read_text(encoding="utf-8").splitlines()]
    if not rows:
        print("保留集为空")
        return 1
    print(f"保留集 {len(rows)} 条 → embedding ...")
    vecs = np.array(OllamaEmbedder().embed_documents([r["quote"] for r in rows]), dtype=np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-9
    sim = vecs @ vecs.T

    # 并查集聚簇
    parent = list(range(len(rows)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(len(rows)):
        for j in range(i + 1, len(rows)):
            if sim[i][j] >= args.threshold:
                a, b = find(i), find(j)
                if a != b:
                    parent[a] = b

    clusters: dict[int, list[int]] = {}
    for i in range(len(rows)):
        clusters.setdefault(find(i), []).append(i)
    multi = {k: v for k, v in clusters.items() if len(v) > 1}

    with (REVIEW / "疑似重复簇.md").open("w", encoding="utf-8") as fh:
        fh.write("# 疑似重复簇（轮 4 · 待子代理确认）\n\n")
        fh.write(f"机器预聚：保留集 {len(rows)} 条，阈值 {args.threshold}，"
                 f"命中 **{len(multi)} 个簇 / {sum(len(v) for v in multi.values())} 条**。\n\n")
        fh.write("> ⚠️ **机器只负责挑出来，不负责判对错。** 高相似 ≠ 同义（前车之鉴：\n")
        fh.write("> 「项目定位」vs「项目铁律」相似度 0.81，其实是两个知识点）。\n")
        fh.write("> 请你逐簇判断：真重复 → 给出**保留哪一条**（其余并入）；不是 → 标「不合并」。\n\n")
        for n, (_, idxs) in enumerate(sorted(multi.items(), key=lambda kv: -len(kv[1])), 1):
            fh.write(f"\n## 簇 {n}（{len(idxs)} 条）\n\n")
            for i in idxs:
                r = rows[i]
                fh.write(f"- `{r['id']}` [{r['type']}] {r['quote']}\n")

    solo = len(rows) - sum(len(v) for v in multi.values())
    print(f"疑似重复 {len(multi)} 簇 / {sum(len(v) for v in multi.values())} 条；"
          f"独立 {solo} 条 ⇒ 若全部确认合并可压到约 {len(multi) + solo} 条")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
