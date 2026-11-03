"""黄金集评测：检索命中率 + MRR（plan1 条目 10）。

## 为什么自己写解析而不是手工填表

黄金集（`PLAN/黄金集-25题-v1.md`）是 Markdown 表格。手工判分 25 题 × k 个结果
= 100+ 次人工比对，且必然出现「算错了但看不出来」的情况。
⇒ **判分器自己解析、自己打分**，任何人重跑都得到同一个数（可复现）。

## 判分口径（诚实版）

黄金集的「期望位置」标的是**文件 + H1篇章 + H2节**，且文件里的声明写着
「答案是否真在正文里写清楚了，尚未逐条验证」。所以分两级：

| 口径 | 判定 | 说明 |
|---|---|---|
| **文件级** | top-k 里有块来自期望文件 | 粗但可靠 —— 文件一定存在 |
| **篇章级** | top-k 里有块的 heading_path 含期望片段 | 细，但受标注格式偏差影响（篇章名写法不统一） |

⚠️ **篇章级偏低不一定是检索差，也可能是标注没对上**。所以两个口径都报，
并把「文件命中但篇章没中」的题单独列出来 —— 那批是标注需要修，不是检索需要修。

用法：
    python scripts/eval_golden.py                      # 默认 BM25+向量混合，并给出纯向量对照
    python scripts/eval_golden.py --no-bm25            # 只跑纯向量（BM25 A/B 的对照组）
    python scripts/eval_golden.py --k 5                # 检索时多取点再算不同 k
    python scripts/eval_golden.py --with-generation    # 连生成一起跑（慢，且要模型）

## BM25 A/B 口径（2026-10-13 加）

混合 = 四路 RRF（kb向量/kb BM25/src向量/src BM25，见 `retrieve.HybridRetriever`）。
对照组 = **最强纯向量基线**（双层融合 `search_fused`，知识层在时自动带上）——
拿「纯原文层」当对照组是不公平的，混合方有四路、对照组只有一路。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

for _k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
    os.environ.pop(_k, None)
os.environ["NO_PROXY"] = "*"
os.environ["no_proxy"] = "*"

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "PLAN" / "黄金集-25题-v1.md"
PERSIST = ROOT / "data" / "chroma"

# 表格行：| R1 | 问题 | 期望位置 |
ROW = re.compile(r"^\|\s*([RAFL]\d+)\s*\|\s*(.+?)\s*\|\s*(.+?)\s*\|\s*$")
FILE_IN_EXPECT = re.compile(r"`(diary-[\d.]+)`")
# 篇章/节片段：期望位置里的中文片段（去掉反引号文件名后剩下的部分）
KIND = {"R": "回忆", "A": "归因", "F": "事实", "L": "定位"}


def parse_golden(path: Path) -> list[dict]:
    """解析黄金集表格 → [{no, kind, question, expect_doc, expect_fragments}]。"""
    out: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        m = ROW.match(line.strip())
        if not m:
            continue
        no, question, expect = m.group(1), m.group(2).strip(), m.group(3).strip()
        fm = FILE_IN_EXPECT.search(expect)
        if not fm:
            continue
        # 去掉文件名后按 · 与 + 切成片段
        # ⚠️ **不能按长度过滤**：期望位置里的节号常是单字（「一」「二」「十九」），
        #    首版用 `len>=2` 过滤 → 篇章级命中率被自己压到 16%（假阴性）。
        frag = FILE_IN_EXPECT.sub(" ", expect)
        # 分隔符要收全：期望位置里的节号常带斜杠/波浪（`一/二`、`二~六`），
        # 只切 `·+` 会让「一/二」整段当一个字面片段去前缀匹配，永远不中
        frags = [f.strip() for f in re.split(r"[·+/~～]", frag) if f.strip()]
        out.append({
            "no": no,
            "kind": KIND.get(no[0], "?"),
            "question": question,
            "expect_doc": fm.group(1),
            "expect_fragments": frags,
        })
    return out


def norm(s: str) -> str:
    """归一化：只保留中英文数字。

    ⚠️ 必须连引号一起去掉 —— 黄金集写「修『回滚失败』」而正文是「修「回滚失败」」，
    标点体系不一致，不归一化就永远匹配不上。
    """
    return re.sub(r"[^0-9A-Za-z\u4e00-\u9fff]+", "", s or "")


def h2_of(meta: dict) -> str:
    """heading_path 末段 = 最细粒度章节。"""
    parts = [p for p in (meta.get("heading_path") or "").split(" > ") if p.strip()]
    return norm(parts[-1]) if parts else ""


def segments_of(meta: dict) -> list[str]:
    """heading_path 归一化后的各段（H1 → H2 → H3），用于逐段匹配。"""
    return [norm(p) for p in (meta.get("heading_path") or "").split(" > ") if p.strip()]


def frag_matches(frag: str, meta: dict) -> bool:
    """期望片段是否落在这条块的 heading_path 上。

    分两种匹配，理由是语义不同：
    - **短片段（1~2 字，如「一」「二」「十九」）** → **前缀**匹配。
      日记的 H2 形如「一、一张截图的路…」，节号总在开头；
      用包含会让「一」误命中「十一」「二十一」。
    - **长片段（≥3 字，如「修回滚失败」「当晚十一」）** → **包含**匹配。
      篇章名常带前后缀（「下半程追加 · 修「回滚失败」：一个合成点击…」），
      只按末段前缀会漏 —— 实测期望标的是 H2 名，而 top-1 的末段是 H3。
    """
    nf = norm(frag)
    if not nf:
        return False
    segs = segments_of(meta)
    if len(nf) <= 2:
        return any(s.startswith(nf) for s in segs)
    return any(nf in s for s in segs)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=5, help="检索 top-k（默认 5）")
    ap.add_argument("--golden", default=str(GOLDEN))
    ap.add_argument("--with-generation", action="store_true", help="同时调模型生成答案（慢）")
    ap.add_argument("--kb", action="store_true", help="（已默认含知识层）保留此参数仅为兼容")
    ap.add_argument("--fused", action="store_true", help="（已是默认行为）保留此参数仅为兼容")
    ap.add_argument("--project", default=None, help="只评某个 source_project（默认全库）")
    ap.add_argument("--no-bm25", action="store_true",
                    help="关掉 BM25 混合检索，只跑纯向量双层融合（A/B 对照组）")
    args = ap.parse_args()

    sys.path.insert(0, str(ROOT / "src"))
    import chromadb
    from chromadb.config import Settings
    from embed import OllamaEmbedder
    from retrieve import HybridRetriever, search, search_fused

    items = parse_golden(Path(args.golden))
    if not items:
        print("黄金集解析到 0 题，检查表格格式")
        return 1

    client = chromadb.PersistentClient(path=str(PERSIST), settings=Settings(anonymized_telemetry=False))
    col = client.get_collection("source_chunks")
    has_kb = any(c.name == "kb_entries" for c in client.list_collections())
    kb_col = client.get_collection("kb_entries") if has_kb else None

    use_bm25 = not args.no_bm25
    print(f"黄金集 {len(items)} 题（{Path(args.golden).name}）· top-k = {args.k}"
          + (" · **BM25 + 向量四路 RRF**" if use_bm25 else " · 纯向量双层融合（对照组）"))
    print(f"原文层 {col.count()} 块"
          + (f" · 知识层 {kb_col.count()} 条" if kb_col is not None else ""))
    print()

    emb = OllamaEmbedder()
    retriever = HybridRetriever(client, emb) if use_bm25 else None
    where = {"source_project": args.project} if args.project else None

    def run(with_bm25: bool) -> list[dict]:
        results = []
        for it in items:
            # A/B 公平性：对照组 = 最强纯向量基线（kb 在时用双层融合），不是纯原文层
            if with_bm25:
                hits = retriever.search(it["question"], k=args.k, where=where)
            elif kb_col is not None:
                hits = search_fused(client, emb, it["question"], k=args.k, where=where)
            else:
                hits = search(col, emb, it["question"], k=args.k, where=where)
            rank_doc = rank_frag = None
            kb_used = 0
            for i, h in enumerate(hits, 1):
                stem = Path(h.origin_file).stem if h.origin_file else ""
                if stem == it["expect_doc"]:
                    if rank_doc is None:
                        rank_doc = i
                    if h.is_kb:
                        kb_used += 1
                    if rank_frag is None and any(frag_matches(f, h.meta) for f in it["expect_fragments"]):
                        rank_frag = i
            results.append({
                **{k: it[k] for k in ("no", "kind", "question", "expect_doc")},
                "rank_doc": rank_doc, "rank_frag": rank_frag, "kb_used": kb_used,
                "top_hits": [
                    {"rank": i, "score": round(h.score, 4),
                     "doc": Path(h.origin_file).stem if h.origin_file else "",
                     "kb": h.is_kb, "trail": h.trail}
                    for i, h in enumerate(hits, 1)
                ],
            })
        return results

    t0 = time.time()
    results = run(use_bm25)
    base_results = run(False) if use_bm25 else None
    dt = time.time() - t0

    # ── 统计 ────────────────────────────────────────────────
    def hit_rate(key: str, k: int) -> float:
        n = sum(1 for r in results if r[key] and r[key] <= k)
        return n / len(results)

    def mrr(key: str) -> float:
        return sum(1 / r[key] for r in results if r[key]) / len(results)

    print(f"耗时 {dt:.1f}s（{dt/len(items):.2f}s/题）\n")
    print("| 口径 | top-1 | top-3 | top-5 | MRR |")
    print("|---|---:|---:|---:|---:|")
    for key, name in (("rank_doc", "文件级"), ("rank_frag", "篇章级")):
        print(f"| {name} | {hit_rate(key,1):.1%} | {hit_rate(key,3):.1%} | "
              f"{hit_rate(key,5):.1%} | {mrr(key):.3f} |")
    print()
    by_kind: dict[str, list] = {}
    for r in results:
        by_kind.setdefault(r["kind"], []).append(r)
    print("| 题型 | 题数 | 文件级 top-3 | 篇章级 top-3 |")
    print("|---|---:|---:|---:|")
    for kind in ("回忆", "归因", "事实", "定位"):
        g = by_kind.get(kind, [])
        if not g:
            continue
        d = sum(1 for r in g if r["rank_doc"] and r["rank_doc"] <= 3) / len(g)
        f = sum(1 for r in g if r["rank_frag"] and r["rank_frag"] <= 3) / len(g)
        print(f"| {kind} | {len(g)} | {d:.1%} | {f:.1%} |")
    print()

    miss_doc = [r for r in results if not r["rank_doc"]]
    doc_not_frag = [r for r in results if r["rank_doc"] and not r["rank_frag"]]
    print(f"## 文件级没命中（{len(miss_doc)} 题）—— 检索问题")
    for r in miss_doc:
        print(f"- `{r['no']}` [{r['kind']}] {r['question']}")
        print(f"  期望 `{r['expect_doc']}`；top-3 实际："
              + " / ".join(f"{h['doc']}({h['score']})" for h in r["top_hits"][:3]))
    print()
    print(f"## 文件命中但篇章没中（{len(doc_not_frag)} 题）—— ⚠️ 多为**标注待核对**，不一定是检索差")
    for r in doc_not_frag:
        print(f"- `{r['no']}` [{r['kind']}] {r['question']}")
        print(f"  期望 `{r['expect_doc']}`；文件级排第 {r['rank_doc']}，实际落在："
              + " / ".join(h["trail"][:28] for h in r["top_hits"][:2]))
    print()

    if base_results is not None:
        def rate(res, key, k):
            return sum(1 for r in res if r[key] and r[key] <= k) / len(res)

        def mrr(res, key):
            return sum(1 / r[key] for r in res if r[key]) / len(res)

        print("## BM25 混合检索到底带来多少增量（唯一硬证据）")
        print()
        print("| 配置 | 文件级 top-1 | top-3 | 篇章级 top-1 | top-3 | MRR(文件) |")
        print("|---|---:|---:|---:|---:|---:|")
        for name, res in (("纯向量双层融合（对照）", base_results),
                          ("BM25+向量四路 RRF", results)):
            print(f"| {name} | {rate(res,'rank_doc',1):.1%} | {rate(res,'rank_doc',3):.1%} | "
                  f"{rate(res,'rank_frag',1):.1%} | {rate(res,'rank_frag',3):.1%} | "
                  f"{mrr(res,'rank_doc'):.3f} |")
        print()
        gained = [r["no"] for r, b in zip(results, base_results)
                  if (r["rank_doc"] or 99) < (b["rank_doc"] or 99)]
        lost = [r["no"] for r, b in zip(results, base_results)
                if (b["rank_doc"] or 99) < (r["rank_doc"] or 99)]
        print(f"- 混合让命中**变好**的题：{gained or '（无）'}")
        print(f"- 混合让命中**变差**的题：{lost or '（无）'}")
        print()

    out = ROOT / "PLAN" / "黄金集评测结果.json"
    out.write_text(json.dumps({"k": args.k, "n": len(results),
                               "bm25": use_bm25, "results": results},
                              ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"逐题明细（含 top-5 命中路径与相似度）已写出 {out.relative_to(ROOT)}")

    if args.with_generation:
        from llm import OllamaChat
        from qa import ask, format_answer
        chat = OllamaChat()
        print("\n=== 连生成一起跑（每题一次模型调用，较慢）===")
        for r in results[:3]:
            print(f"\n### {r['no']} {r['question']}")
            hits = search(col, emb, r["question"], k=args.k)
            print(format_answer(ask(r["question"], hits, chat)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())