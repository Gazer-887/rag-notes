"""问答 CLI —— 第一期闭环入口。

用法：
    python src/cli.py "为什么不能事后补偿？"
    python src/cli.py -i                       # 交互模式（多轮）
    python src/cli.py "问题" --show-hits -v    # 顺便看检索到了什么（核对溯源用）

设计要点：
- **先打检索结果，再打答案**（`--show-hits`）—— 用户能一眼看出「它凭什么这么答」，
  这是个人笔记问答唯一可信的验收方式
- 知识层未建时**不报错**，自动只走原文层（双层架构的 graceful 降级）
- 本地服务零花费、不出机：默认 `http://127.0.0.1:11434`

⚠️ Ollama 服务不常驻，报连接错误时先起服务：
    ollama serve
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

# ⚠️ 必须在 import httpx / openai 之前清代理：两者都会读环境变量，
#    而全局代理会把到本机 127.0.0.1 的请求也劫走（见 `problem/003` 坑 C）。
#    走 `trust_env=False` 做不到 —— 那要改各库的调用方式，统一在这里屏蔽更省事。
for _k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
    os.environ.pop(_k, None)
os.environ["NO_PROXY"] = "*"
os.environ["no_proxy"] = "*"

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PERSIST = "data/chroma"
DEFAULT_K = 5


def _ensure_service(base_url: str) -> None:
    """服务不常驻 —— 先探再问，给一句能直接复制执行的提示。"""
    from llm import ensure_service

    ensure_service(base_url)


def main() -> int:
    ap = argparse.ArgumentParser(description="私人笔记问答（双层 RAG）")
    ap.add_argument("question", nargs="?", help="要问的问题")
    ap.add_argument("-i", "--interactive", action="store_true", help="交互模式（Ctrl-C 退出）")
    from config import load_config
    cfg = load_config()
    ap.add_argument("--persist", default=cfg["persist_dir"], help="Chroma 目录（默认取 wenqu.config.json）")
    ap.add_argument("--k", type=int, default=DEFAULT_K, help=f"原文层 top-k（默认 {DEFAULT_K}）")
    ap.add_argument("--model", default=cfg["model"], help="生成模型（默认取配置/llm.DEFAULT_MODEL）")
    ap.add_argument("--base-url", default=cfg["base_url"])
    ap.add_argument("--show-hits", action="store_true", help="打印检索到的原文块")
    ap.add_argument("--no-bm25", action="store_true",
                    help="关掉 BM25 混合检索，只走向量检索（A/B 对比用；默认开 BM25）")
    ap.add_argument("--no-expand-neighbors", action="store_true",
                    help="关掉同文件相邻块扩展（默认开 —— 归因型 A/B：3 更完整 / 其余持平 / 0 变差）")
    ap.add_argument("--project", default=None, help="只检索某个 source_project（默认全部）")
    ap.add_argument("--project-name", default=None,
                    help="可选：把项目名注入 prompt（默认不注入 —— 代码里不留私人痕迹）")
    args = ap.parse_args()

    sys.path.insert(0, str(ROOT / "src"))
    import chromadb
    from chromadb.config import Settings
    from embed import OllamaEmbedder
    from llm import DEFAULT_MODEL, OllamaChat, ensure_service
    from qa import ask, format_answer
    from retrieve import HybridRetriever, find_pinned, has_collection, search, search_fused

    if not args.question and not args.interactive:
        ap.error("给个问题，或用 -i 进交互模式")

    _ensure_service(args.base_url)

    persist = Path(args.persist).expanduser()
    if not persist.is_absolute():
        persist = ROOT / persist
    if not persist.exists():
        print(f"⚠️ 找不到向量库 {persist}", file=sys.stderr)
        print(f"   先入库： python src/index.py <语料目录> {args.persist} --project <项目名>",
              file=sys.stderr)
        return 2

    client = chromadb.PersistentClient(path=str(persist), settings=Settings(anonymized_telemetry=False))
    kb_ready = has_collection(client, "kb_entries")
    col = client.get_collection("source_chunks")
    total = col.count()
    kb_total = client.get_collection("kb_entries").count() if kb_ready else 0
    print(f"原文层 {total} 块 · 知识层 {kb_total if kb_ready else 0} 条"
          f"{'' if kb_ready else '（未建，只走原文层）'} · 模型 {args.model or DEFAULT_MODEL}\n")

    embedder = OllamaEmbedder(model=cfg["embed_model"],
                             base_url=args.base_url.rstrip("/") + "/v1")
    chat = OllamaChat(model=args.model or DEFAULT_MODEL, base_url=args.base_url)
    where = {"source_project": args.project} if args.project else None

    # BM25 + 向量四路 RRF 融合（默认开）。索引在此构建一次，交互模式多轮复用；
    # --no-bm25 退化为纯向量双层融合（黄金集 A/B 的对照组）。
    # 邻块扩展：**问答环节默认开**（2026-10-13 归因 A/B：3 更完整 / 其余持平 / 0 变差，
    # 材料 +77% 成本可控，learnings/005）。类默认仍为关 —— 评测脚本的判分序列宁可零扰动。
    retriever = HybridRetriever(client, embedder,
                                expand_neighbors=not args.no_expand_neighbors)

    # 常驻材料：术语词典里的「已被修订的内容」——实测放进文件里召不回来，
    # 必须无条件排在材料最前，否则答案会引用已作废的选型（见 retrieve.find_pinned）
    pinned = find_pinned(col, "已被修订")
    if pinned:
        print(f"⚠️ 常驻修订提示 {len(pinned)} 块已置顶（术语词典里有选型已被 decisions/002 修订）\n")

    def do(question: str) -> None:
        # ⚠️ 双层用**融合排序**而非分层拼接（实测拼接会让 top-3 从 96% 掉到 64%，
        #    见 `retrieve.search_fused` 的说明）。未建知识层时自然退化为单层。
        # BM25 与向量同为 RRF 排名融合（BM25 分与相似度量纲不同，不能分数相加）。
        if args.no_bm25:
            hits = (search_fused(client, embedder, question, k=args.k, where=where)
                    if kb_ready else search(col, embedder, question, k=args.k, where=where))
            unit = "相似"
        else:
            hits = retriever.search(question, k=args.k, where=where)
            unit = "融合"
        if args.show_hits and hits:
            n_main = sum(1 for h in hits if not h.meta.get("ctx_of"))
            extra = f"（+{len(hits) - n_main} 上下文块）" if len(hits) > n_main else ""
            print(f"— 检索到 {n_main} 块{extra} —")
            i = 0
            for h in hits:
                if h.meta.get("ctx_of"):
                    print(f"  —（同章节上下文）{h.text.strip()[:80].replace(chr(10), ' ')}…")
                    continue
                i += 1
                tag = "知识层" if h.is_kb else "原文层"
                print(f"[{i}]（{tag}）{h.label()}  ({unit} {h.score:.3f})")
                print(f"    {h.text.strip()[:120].replace(chr(10), ' ')}…")
            print()
        print(format_answer(ask(question, hits, chat, pinned=pinned,
                                     project_name=args.project_name)))
        print()

    if args.question:
        do(args.question)
    if args.interactive:
        print("交互模式（输入空行或 Ctrl-C 退出）\n")
        try:
            while True:
                q = input("问> ").strip()
                if q:
                    do(q)
        except (EOFError, KeyboardInterrupt):
            print("\n再见。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())