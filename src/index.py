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
    """把 chunks 写入 collection（幂等，按 `chunk_id` upsert）。返回写入条数。"""
    total = 0
    items = list(chunks)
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


if __name__ == "__main__":  # 手工冒烟 / 入库：python src/index.py <语料目录> <持久化目录> --project <名>
    import argparse
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from embed import OllamaEmbedder
    from ingest import load_corpus

    ap = argparse.ArgumentParser(description="原文层入库（Chunk → embedding → Chroma）")
    ap.add_argument("corpus", nargs="?", default="resources/synth_corpus",
                    help="语料目录（默认指向示例语料，绝不指向真笔记）")
    ap.add_argument("persist", nargs="?", default="data/chroma", help="Chroma 持久化目录")
    ap.add_argument("--project", default="example", help="source_project 取值")
    ap.add_argument("--collection", default=DEFAULT_COLLECTION)
    args = ap.parse_args()

    chunks = load_corpus(args.corpus, source_project=args.project)
    emb = OllamaEmbedder()
    col = open_collection(args.persist, name=args.collection)
    n = upsert_chunks(col, chunks, emb)
    print(f"已写入 {n} 块 → {args.persist} / collection={col.name} "
          f"(source_project={args.project}), 当前总数 {col.count()}")
