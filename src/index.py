"""原文层入库：Chunk → embedding → Chroma `source_chunks`。

## 红线（`NOTEBOOK/decisions/002` §七）

⚠️ **必须显式禁用 Chroma 的默认嵌入函数**，否则它会联网下载自己的 ONNX 模型 ——
既违反「全本地零云端」红线，又会导致「**以为是千问在干活、实际不是**」的假象。

本模块两道保险：

1. `get_or_create_collection(embedding_function=None)` 显式禁用
   （实测 chromadb 1.5.9 下确实为 `NoneType`，不会被替换成 `DefaultEmbeddingFunction`）
2. **永远显式传 `embeddings=`** —— 即使将来某版本把 `None` 换回默认实现，
   只要调用方传了向量，Chroma 就没有机会去调它

## 检索文本与生成文本分离（decisions/002 §三）

* **向量化输入** = `heading_path + 正文`（B 方案：短块无锚点会「向量飘」，拼路径可显著改善）
* **存进 `documents` 的** = 干净原文（否则模型会把路径当内容读进去）

## 幂等

文档 ID 用 `chunk_id`（内容哈希 sha1）⇒ 重复入库是「**更新**」而非「重复插入」，
这是增量入库（可成长定位的核心需求）的地基。
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import chromadb
from chromadb.config import Settings

from embed import Embedder

DEFAULT_COLLECTION = "source_chunks"
ROOT = Path(__file__).resolve().parent.parent


def open_collection(persist_dir: str | Path, name: str = DEFAULT_COLLECTION):
    """打开（或创建）持久化 collection，**显式禁用** Chroma 默认嵌入函数。"""
    client = chromadb.PersistentClient(
        path=str(persist_dir),
        settings=Settings(anonymized_telemetry=False),
    )
    return client.get_or_create_collection(
        name=name,
        embedding_function=None,          # ⚠️ 红线：不显式禁用它会自己下 ONNX 模型
        metadata={"hnsw:space": "cosine"},
    )


def index_text(chunk) -> str:
    """**向量化输入**：标题路径 + 正文（生成文本另存为 `documents`）。"""
    bc = chunk.breadcrumb
    return f"{bc}\n{chunk.text}" if bc else chunk.text


def upsert_chunks(collection, chunks: Sequence, embedder: Embedder, *, batch_size: int = 64) -> int:
    """把 chunks 写入 collection（幂等，按 `chunk_id` upsert）。返回写入条数。

    ⚠️ 同一批内必须先按 `chunk_id` 去重：chunk_id 是内容哈希，长文里重复出现的
    同名小节 / 重复段落会生成相同 id，而 Chroma 的 upsert 拒绝批内重复 id
    （真实语料首次导入时 4 个重复 id 直接让整批失败）。
    """
    total = 0
    items = []
    seen: set[str] = set()
    for c in chunks:
        cid = c.chunk_id
        if cid in seen:
            continue
        seen.add(cid)
        items.append(c)
    for i in range(0, len(items), batch_size):
        part = items[i : i + batch_size]
        collection.upsert(
            ids=[c.chunk_id for c in part],
            embeddings=embedder.embed_documents([index_text(c) for c in part]),
            documents=[c.text for c in part],
            metadatas=[dict(c.meta) for c in part],
        )
        total += len(part)
    return total


def count(collection) -> int:
    return collection.count()


def existing_ids(collection, where: dict | None = None) -> set[str]:
    """取库里已有的全部 chunk_id（不做任何 embedding 计算）。

    ⚠️ `include=[]` 是 Chroma 明确支持的「只要 id」——增量索引的关键：
    拿到 id 集合就能算出差集，**只对新增/变更的块调嵌入模型**。
    实测 1070 块取 id 是毫秒级，而全量重算 embedding 要 1~2 分钟。
    """
    got = collection.get(where=where or None, include=[])
    return set(got["ids"])


def upsert_incremental(collection, chunks: Sequence, embedder: Embedder, *,
                      batch_size: int = 64) -> dict:
    """**增量入库**：只对「库里没有的块」算 embedding 并写入。

    ## 为什么需要它

    「可成长知识库」是这个项目的定位（`decisions/002` §二·二：增量入库是核心需求）。
    chunk_id 是内容哈希，所以重复入库**不会产生重复**（全量重跑也幂等）——
    但**全量重跑会把 1000 多块全部重新算一遍 embedding**，只为新增的 30 块。
    embedding 是最贵的一步，不能浪费。

    ## 三种情况自动分流

    | 情况 | 判据 | 动作 |
    |---|---|---|
    | 新增 | chunk_id 不在库里 | 算 embedding + upsert |
    | **变更** | chunk_id 是内容哈希 ⇒ 文本变了哈希就变 | 等价于「新增」，旧块靠 `--prune` 清 |
    | 未变 | chunk_id 已存在 | **跳过，连文本都不读 embedding** |

    ⚠️ 返回值里的 `unchanged` 是本方法的主要价值：**它是「增量」这一点的证据**。
    """
    known = existing_ids(collection)
    todo = []
    seen: set[str] = set()
    for c in chunks:
        cid = c.chunk_id
        if cid in known or cid in seen:
            continue
        seen.add(cid)
        todo.append(c)
    skipped = len(chunks) - len(todo)
    written = upsert_chunks(collection, todo, embedder, batch_size=batch_size) if todo else 0
    return {"total": len(chunks), "written": written, "unchanged": skipped,
            "new_ids": [c.chunk_id for c in todo]}


def prune_orphans(collection, chunks: Sequence, *, dry_run: bool = False) -> list[str]:
    """删掉「语料里已不存在」的孤儿块（源文件被删 / 段落被删 / 内容改写）。

    ⚠️ **默认不自动执行** —— 传 `chunks` 时它意味着「以这批语料为准」，
    而入库往往只传了新增的那一篇，此时它会把其它篇全当成孤儿。
    ⇒ 必须由调用方显式确认语料范围，CLI 里对应 `--prune` 且**只在给了全量语料时可用**。
    """
    want = {c.chunk_id for c in chunks}
    orphans = sorted(existing_ids(collection) - want)
    if orphans and not dry_run:
        collection.delete(ids=orphans)
    return orphans


if __name__ == "__main__":  # 手工冒烟 / 入库
    import argparse
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from embed import OllamaEmbedder
    from ingest import load_corpus

    from config import load_config
    cfg = load_config()
    ap = argparse.ArgumentParser(description="原文层入库（Chunk → embedding → Chroma）")
    ap.add_argument("corpus", nargs="?", default=cfg["corpus_dir"],
                    help="语料目录 **或单个 .md 文件**（默认取 wenqu.config.json，复现包指向示例语料）")
    ap.add_argument("persist", nargs="?", default=cfg["persist_dir"], help="Chroma 持久化目录")
    ap.add_argument("--project", default=cfg["project"], help="source_project 取值")
    ap.add_argument("--doc-type", default="diary", help="doc_type 取值（diary/notebook/plan/doc）")
    ap.add_argument("--collection", default=DEFAULT_COLLECTION)
    ap.add_argument("--incremental", action="store_true",
                    help="增量入库：只对库里没有的块算 embedding（新增笔记时用）")
    ap.add_argument("--prune", action="store_true",
                    help="删掉语料里已不存在的孤儿块。⚠️ 只在 corpus 给的是**全量**语料时用，"
                         "否则会把没传的其它篇全当孤儿删掉")
    args = ap.parse_args()

    corpus = Path(args.corpus).expanduser()
    if not corpus.is_absolute() and not corpus.exists():
        corpus = ROOT / corpus
    persist_dir = Path(args.persist).expanduser()
    if not persist_dir.is_absolute():
        persist_dir = ROOT / persist_dir
    chunks = load_corpus(corpus, source_project=args.project, doc_type=args.doc_type)
    # ⚠️ **空文件不能让整批失败**（实测：`load_corpus` 对空文件返回 0 块，
    # 而笔记目录里混进一个空文件是常事 —— 空的编辑器草稿 / 误建的占位）。
    # 所以只有「全部切不出块」才算错误；部分为空时跳过并报数。
    n_files = 1 if corpus.is_file() else len([p for p in corpus.rglob("*.md")])
    n_empty = n_files - len({c.source for c in chunks})
    if not chunks:
        # ⚠️ 本段在 `if __name__ == "__main__"` 的模块级块里，没有函数可 return
        if n_files:
            raise SystemExit(f"⚠️ {n_files} 个文件都切不出块（内容为空？）—— 没有什么可入库")
        raise SystemExit(f"⚠️ 没找到 .md 文件：{corpus}")
    if n_empty > 0:
        print(f"ℹ️ 跳过 {n_empty} 个空/无内容文件（不影响其余入库）")
    emb = OllamaEmbedder(model=cfg["embed_model"],
                         base_url=cfg["base_url"].rstrip("/") + "/v1")
    col = open_collection(persist_dir, name=args.collection)
    before = col.count()

    if args.incremental:
        r = upsert_incremental(col, chunks, emb)
        print(f"增量入库：{r['total']} 块 → 新增/变更 {r['written']} · "
              f"未变跳过 {r['unchanged']}（跳过即本次省下的 embedding 计算）")
    else:
        n = upsert_chunks(col, chunks, emb)
        print(f"已写入 {n} 块")

    if args.prune:
        orphans = prune_orphans(col, chunks)
        print(f"{'已删除' if orphans else '无'}孤儿块 {len(orphans)} 个"
              + ("（源文件被删或内容改写）" if orphans else ""))

    print(f"→ {args.persist} / collection={col.name} (source_project={args.project}), "
          f"当前总数 {col.count()}" + (f"（入库前 {before}）" if args.prune else ""))
