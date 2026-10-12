"""给知识层建「语义关联边」—— related 字段的机器填充（2026-10-13）。

## 为什么需要它

kb_entries 277 条的 `related` **全是空的**（实测 2026-10-13）：
建库脚本只把「同义簇 leader」写进 related，而簇在漏斗里被过滤干净了。
verbatim 条目正文是原文一句，也没有 [[]] 互链 ⇒ **知识层当前是一堆孤点**，
Obsidian graph view 打开是一片散点，一跳扩展无图可跳。

## 边的来源：向量近邻，不是 LLM 抽取

- 277 条的 embedding 已在库里，互相算余弦相似度，每条取 top-N 近邻
- 「假绿灯」和「合成事件」语义相近 ⇒ 相似度高 ⇒ 连边 —— 这正是「相近知识点
  相互关联」的机器实现
- **边是算出来的，不是抽出来的** —— 零幻觉，任何人重跑同一结果（可复现）
  对比 decisions/006 的教训：让模型「生成」关联，同题重跑一致率 0%

## 幂等与安全

- 只 `update` metadata（`related` 字段），**不动向量不重算 embedding**
  （chromadb 的 update 部分更新，实测验证过）
- 重跑结果确定（排序稳定），可反复执行
- `--dry-run` 只报数不写库

用法：
    python scripts/build_related.py                    # top-3 / 阈值 0.60
    python scripts/build_related.py --top 5 --min-sim 0.55
    python scripts/build_related.py --dry-run          # 只看会长什么样
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main() -> int:
    ap = argparse.ArgumentParser(description="知识层语义关联边：向量近邻填充 related")
    ap.add_argument("--top", type=int, default=3, help="每条连几个近邻（默认 3）")
    ap.add_argument("--min-sim", type=float, default=0.60,
                    help="相似度阈值，低于不连（默认 0.60）")
    ap.add_argument("--dry-run", action="store_true", help="只报数不写库")
    args = ap.parse_args()

    import chromadb
    from chromadb.config import Settings

    client = chromadb.PersistentClient(path=str(ROOT / "data" / "chroma"),
                                       settings=Settings(anonymized_telemetry=False))
    kb = client.get_collection("kb_entries")
    got = kb.get(include=["embeddings", "metadatas"])
    ids, embs, metas = got["ids"], got["embeddings"], got["metadatas"]
    if not ids:
        print("kb_entries 为空，先跑 build_kb_entries.py")
        return 1

    # 文件名 ←→ 位置（related 存文件名， Obsidian 里点得开）
    files = [m.get("source_file") or "" for m in metas]

    # 余弦相似度（向量各自归一化后点积；Ollama 输出通常已归一化，这里双保险）
    import math
    def norm(v):
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / n for x in v]

    vecs = [norm(e) for e in embs]
    n = len(ids)
    updates: list[tuple[str, str, list[tuple[str, float]]]] = []
    for i in range(n):
        sims = []
        for j in range(n):
            if i == j:
                continue
            s = sum(a * b for a, b in zip(vecs[i], vecs[j]))
            if s >= args.min_sim:
                sims.append((files[j], s))
        sims.sort(key=lambda x: -x[1])
        top = sims[: args.top]
        updates.append((ids[i], ",".join(f for f, _ in top), top))

    n_linked = sum(1 for _, r, _ in updates if r)
    n_edges = sum(len(t) for _, _, t in updates)
    print(f"kb_entries {n} 条 · 阈值 {args.min_sim} · top-{args.top}")
    print(f"有邻里的条目：{n_linked}/{n} · 连边总数：{n_edges}（平均 {n_edges / n:.1f} 条/目）")
    print(f"仍是孤点：{n - n_linked} 条（语义上确实没近邻，或低于阈值）")

    # 样本：连边最多的几条 + 相似度区间
    with_edge = [(files[i], t) for i, (_, r, t) in enumerate(updates) if r]
    with_edge.sort(key=lambda x: -len(x[1]))
    print("\n连边最多的 5 条：")
    for f, t in with_edge[:5]:
        print(f"  《{f[:44]}》")
        for nf, s in t:
            print(f"      → 《{nf[:40]}》  ({s:.3f})")
    all_sims = [s for _, _, t in updates for _, s in t]
    if all_sims:
        all_sims.sort()
        print(f"\n全部边的相似度：min {all_sims[0]:.3f} / 中位 {all_sims[len(all_sims)//2]:.3f} / max {all_sims[-1]:.3f}")

    if args.dry_run:
        print("\n（dry-run，未写库）")
        return 0

    # 只更新 related，其余 metadata 原样带回（update 是全量替换语义）
    for cid, related, _ in updates:
        m = metas[ids.index(cid)]
        kb.update(ids=[cid], metadatas=[{**m, "related": related}])
    print(f"\n已写回 {len(updates)} 条的 related（metadata only，向量未动）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
