"""BM25 诊断：四配置对比，定位负增量根因（2026-10-13）。

## 背景

`eval_golden.py` 实测：BM25+向量四路 RRF 相比纯向量双层融合是**负增量**
（top-3 92%→84%，7 题变差 1 题变好）。本脚本回答一个问题：

    **是「BM25 本身无用」，还是「kb 短句污染了 BM25 路」？**

kb 条目是 verbatim **一句话**短文档，BM25 的文档长度归一化（b 参数）
对短文档有偏置 —— tf 占比天然高，容易在关键词路挤占排名。若关掉 kb 的
BM25 路后指标回来，根因即此；若仍负，则是 BM25 路本身与这个语料不合。

## 四种配置

| 配置 | 向量路 | BM25 路 |
|---|---|---|
| A 纯向量（基线） | kb + src | 无 |
| B 四路 RRF（现状） | kb + src | kb + src |
| C kb 关 BM25 | kb + src | 仅 src |
| D kb 整体退出 | 仅 src | 仅 src |

用法：python scripts/diag_bm25.py
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import chromadb
from chromadb.config import Settings
from embed import OllamaEmbedder
from retrieve import HybridRetriever, search_fused

from eval_golden import frag_matches, parse_golden  # noqa: E402

PERSIST = ROOT / "data" / "chroma"
GOLDEN = ROOT / "PLAN" / "黄金集-25题-v1.md"
K = 5


def evaluate(items, client, emb, cfg: str) -> tuple[float, float, float]:
    """跑一种配置，返回 (文件级 top-3, 篇章级 top-3, MRR文件)。"""
    if cfg == "A":
        retriever = None
    elif cfg == "B":
        retriever = HybridRetriever(client, emb)
    elif cfg == "C":
        retriever = HybridRetriever(client, emb, kb_bm25=False)
    elif cfg == "C-":
        retriever = HybridRetriever(client, emb, kb_bm25=False, expand_related=False)
    else:  # D：kb 整体退出混合（传一个不存在的层名 ⇒ has_collection 判 False）
        retriever = HybridRetriever(client, emb, kb_name="__disabled__")

    n_doc = n_frag = 0
    mrr = 0.0
    for it in items:
        hits = (search_fused(client, emb, it["question"], k=K)
                if retriever is None else retriever.search(it["question"], k=K))
        rank_doc = rank_frag = None
        for i, h in enumerate(hits, 1):
            stem = Path(h.origin_file).stem if h.origin_file else ""
            if stem == it["expect_doc"]:
                if rank_doc is None:
                    rank_doc = i
                if rank_frag is None and any(frag_matches(f, h.meta) for f in it["expect_fragments"]):
                    rank_frag = i
        n_doc += bool(rank_doc and rank_doc <= 3)
        n_frag += bool(rank_frag and rank_frag <= 3)
        mrr += 1 / rank_doc if rank_doc else 0.0
    n = len(items)
    return n_doc / n, n_frag / n, mrr / n


def main() -> int:
    items = parse_golden(GOLDEN)
    client = chromadb.PersistentClient(path=str(PERSIST), settings=Settings(anonymized_telemetry=False))
    emb = OllamaEmbedder()

    print(f"BM25 诊断 · {len(items)} 题 · top-k = {K}\n")
    print("| 配置 | 向量路 | BM25 路 | 文件级 top-3 | 篇章级 top-3 | MRR |")
    print("|---|---|---|---:|---:|---:|")
    names = {"A": ("纯向量(基线)", "kb+src", "—"),
             "B": ("四路 RRF(现状)", "kb+src", "kb+src"),
             "C": ("kb 关 BM25", "kb+src", "仅 src"),
             "C-": ("kb 关 BM25·无扩展", "kb+src", "仅 src"),
             "D": ("kb 整体退出", "仅 src", "仅 src")}
    t0 = time.time()
    for cfg in ["A", "B", "C", "C-", "D"]:
        d, f, m = evaluate(items, client, emb, cfg)
        n = names[cfg]
        print(f"| {n[0]} | {n[1]} | {n[2]} | {d:.1%} | {f:.1%} | {m:.3f} |")
    print(f"\n耗时 {time.time() - t0:.1f}s")
    print("注：C = 现行默认（kb_bm25=False + 一跳扩展 on）；C- = 关扩展的对照组")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
