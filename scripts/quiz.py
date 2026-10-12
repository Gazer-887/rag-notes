"""随机出题测验工具 —— 随堂小考版「问一遍，看系统答得怎么样」。

## 为什么是它补上了评测盲区

黄金集 25 题全是**定位/细节型**（「9月12号那个bug根因是什么」），
`decisions/006` §7.5 已注明：这套题**测不出知识层在概念问答上的价值** ——
题型偏科等于给系统判偏科。

本工具的题库直接来自 **`Oh_My_RAG/` 的 277 条知识条目本身**：
拿条目标标题当问题（「《别另起一套》讲的是什么？」），期望它被一问即知。
这是「概念问答」题型的自动化来源，不需人工出题。

## 三种题库

| --from | 题源 | 判分 |
|---|---|---|
| `kb`（默认） | Oh_My_RAG 条目 → 概念题 | 知识层命中该条目 + 原文层命中溯源文件 |
| `golden` | 黄金集 25 题 | 文件级 + 篇章级（复用 eval_golden 口径） |
| `all` | 两者合并 | 各自口径 |

## 用法

    python scripts/quiz.py                        # 默认 kb 题库随机 5 题，含生成
    python scripts/quiz.py --n 8 --seed 42        # 可复现的一轮
    python scripts/quiz.py --from golden --n 5    # 考黄金集
    python scripts/quiz.py --no-generate          # 只测检索不生成（快，秒出）
    python scripts/quiz.py --save                 # 结果落 notes/quiz-results/

⚠️ Ollama 服务不常驻，生成模式用前先探（`curl -s --noproxy '*' -m 3
   http://127.0.0.1:11434/api/version`）。
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from pathlib import Path

for _k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
    os.environ.pop(_k, None)
os.environ["NO_PROXY"] = "*"
os.environ["no_proxy"] = "*"

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

KB_DIR = ROOT / "Oh_My_RAG"
GOLDEN = ROOT / "PLAN" / "黄金集-25题-v1.md"
PERSIST = ROOT / "data" / "chroma"

from eval_golden import frag_matches  # noqa: E402  (parse_golden 在 load_golden_questions 内按需导入)

_TITLE_RE = re.compile(r"^title:\s*(.+?)\s*$", re.M)
_FILE_RE = re.compile(r"source_loc:\s*\n(?:[ \t]+.*\n)*?[ \t]+file:\s*(\S+)", re.M)


def _clean_title(t: str) -> str:
    """问句用的标题：剥掉 markdown 标记（` * _ #）与尾部截断号。

    题库标题直接取自原文句子，带 `` ` `` 反引号、`**` 粗体、尾部 `…` 是常态
    （verbatim 条目截到标点加 `…` 标示截断）—— 拼进「《X》讲的是什么」
    会读成书面语事故。判分仍用原始文件名，不受影响。
    """
    t = re.sub(r"[`*_#>]+", "", t or "")
    t = re.sub(r"[.。…、，,~\s]+$", "", t).strip()
    return t


# ------------------------------------------------------------------ 题库加载

def _kb_meta(raw: str) -> tuple[str, str]:
    """从 kb 条目原文抓 (title, source_loc.file)。

    ⚠️ 不复用 `ingest.parse_frontmatter` —— 它只解析扁平 key: value，
    嵌套的 `source_loc:` 子键会被当成带缩进的怪 key。这里正则直取，
    只为测验工具服务，不进检索链路。
    """
    mt = _TITLE_RE.search(raw)
    mf = _FILE_RE.search(raw)
    title = mt.group(1).strip() if mt else ""
    src_file = mf.group(1).strip() if mf else ""
    return title, src_file


def load_kb_questions(kb_dir: Path = KB_DIR) -> list[dict]:
    """Oh_My_RAG 条目 → 概念题。跳过硬编码排除（说明.md 等无 frontmatter 的）。"""
    out: list[dict] = []
    for p in sorted(kb_dir.glob("*.md")):
        raw = p.read_text(encoding="utf-8")
        title, src_file = _kb_meta(raw)
        if not title or not src_file:
            continue
        out.append({
            "qid": f"kb-{len(out) + 1:03d}",
            "kind": "概念题",
            "question": f"《{_clean_title(title)}》讲的是什么？",
            "question_bare": _clean_title(title),
            "expect_kb": p.name,          # 判分：知识层命中该条目文件
            "expect_doc": src_file,       # 判分：原文层命中溯源文件
            "expect_fragments": None,
        })
    return out


def load_golden_questions(golden: Path = GOLDEN) -> list[dict]:
    """黄金集 → 定位/细节题（复用 eval_golden 的解析与口径）。"""
    from eval_golden import parse_golden
    out: list[dict] = []
    for it in parse_golden(golden):
        out.append({
            "qid": it["no"],
            "kind": f"{it['kind']}题",
            "question": it["question"],
            "question_bare": it["question"],
            "expect_kb": None,
            "expect_doc": it["expect_doc"],
            "expect_fragments": it["expect_fragments"],
        })
    return out


def load_questions(source: str) -> list[dict]:
    if source == "kb":
        return load_kb_questions()
    if source == "golden":
        return load_golden_questions()
    return load_kb_questions() + load_golden_questions()


# ------------------------------------------------------------------ 判分

def judge(hits: list, q: dict) -> dict:
    """返回该题的命中情况。kb 题判「知识层命中条目」+「原文层命中溯源文件」；
    golden 题判「文件级」+「篇章级」（篇章口径复用 eval_golden.frag_matches）。
    """
    kb_rank = doc_rank = frag_rank = None
    for i, h in enumerate(hits, 1):
        origin = Path(h.origin_file).name if h.origin_file else ""
        if q["expect_kb"] and h.is_kb and h.source_file == q["expect_kb"] and kb_rank is None:
            kb_rank = i
        if origin == q["expect_doc"]:
            if doc_rank is None:
                doc_rank = i
                if q["expect_fragments"] and frag_rank is None:
                    if any(frag_matches(f, h.meta) for f in q["expect_fragments"]):
                        frag_rank = i
    return {"kb_rank": kb_rank, "doc_rank": doc_rank, "frag_rank": frag_rank}


def _avg_rank(ranks: list[int | None]) -> float | None:
    got = [r for r in ranks if r]
    return round(sum(got) / len(got), 2) if got else None


# ------------------------------------------------------------------ 主流程

def main() -> int:
    ap = argparse.ArgumentParser(description="随机出题测验（随堂小考版 RAG 自测）")
    ap.add_argument("--from", dest="source", default="kb",
                    choices=["kb", "golden", "all"], help="题库（默认 kb：知识条目概念题）")
    ap.add_argument("--n", type=int, default=5, help="抽几题（默认 5）")
    ap.add_argument("--seed", default=None, help="随机种子（给了才可复现）")
    ap.add_argument("--k", type=int, default=5, help="检索 top-k（默认 5）")
    ap.add_argument("--q-style", default="full", choices=["full", "bare"],
                    help="问句风格：full=《标题》讲的是什么（默认）；bare=光标题")
    ap.add_argument("--no-generate", action="store_true",
                    help="只测检索不调模型生成（秒出，判分照样给）")
    ap.add_argument("--no-expand", action="store_true",
                    help="关掉一跳图扩展（related 邻居不进场，A/B 对照用）")
    ap.add_argument("--save", action="store_true", help="结果落 notes/quiz-results/")
    args = ap.parse_args()

    import chromadb
    from chromadb.config import Settings
    from embed import OllamaEmbedder
    from retrieve import HybridRetriever

    pool = load_questions(args.source)
    if not pool:
        print(f"题库 {args.source} 为空")
        return 1
    rng = random.Random(args.seed)
    n = min(args.n, len(pool))
    items = rng.sample(pool, n)

    client = chromadb.PersistentClient(path=str(PERSIST), settings=Settings(anonymized_telemetry=False))
    emb = OllamaEmbedder()
    retriever = HybridRetriever(client, emb, expand_related=not args.no_expand)
    chat = None
    if not args.no_generate:
        from llm import OllamaChat
        chat = OllamaChat()

    print(f"\n📋 随堂测验 · 题库 {args.source}（{len(pool)} 题中随机抽 {n}）"
          f"{'' if args.seed is None else f' · seed={args.seed}'}"
          f"{' · 纯检索模式' if args.no_generate else ''}\n")

    t0 = time.time()
    records: list[dict] = []
    for idx, q in enumerate(items, 1):
        question = q["question"] if args.q_style == "full" else q["question_bare"]
        hits = retriever.search(question, k=args.k)
        j = judge(hits, q)

        answer_text = ""
        if chat is not None and hits:
            from qa import ask
            answer_text = ask(question, hits, chat).text

        print(f"━━━ 第 {idx}/{n} 题 · {q['kind']}（{q['qid']}）━━━")
        print(f"问：{question}\n")
        if answer_text:
            print(f"系统答案：\n{answer_text.strip()}\n")
        elif hits:
            print("（纯检索模式，不生成）\n")
        else:
            print("系统答案：（没检索到材料）\n")
        if hits:
            print("命中：")
            for i, h in enumerate(hits, 1):
                tag = "知识层" if h.is_kb else "原文层"
                star = ""
                if q["expect_kb"] and h.is_kb and h.source_file == q["expect_kb"]:
                    star = "  ⬅ 期望条目"
                elif Path(h.origin_file).name == q["expect_doc"]:
                    star = "  ⬅ 期望文件"
                print(f"  [{i}]（{tag}）{h.label()}{star}")
        verdict = []
        if j["kb_rank"]:
            verdict.append(f"✅ 知识层第 {j['kb_rank']} 命中")
        elif q["expect_kb"]:
            verdict.append("❌ 知识层未命中该条目")
        if j["doc_rank"]:
            verdict.append(f"✅ 原文层第 {j['doc_rank']} 命中")
        else:
            verdict.append("❌ 原文层未命中")
        print(f"\n判定：{' · '.join(verdict)}\n")

        records.append({"qid": q["qid"], "kind": q["kind"], "question": question,
                        "answer": answer_text, **j,
                        "top": [{"rank": i, "kb": h.is_kb,
                                 "file": Path(h.origin_file).name if h.origin_file else "",
                                 "trail": h.trail} for i, h in enumerate(hits, 1)]})

    # ── 汇总 ────────────────────────────────────────────────
    print("━━━ 汇总 ━━━")
    n_kb = sum(1 for r in records if r["kind"] == "概念题")
    if n_kb:
        hit = sum(1 for r in records if r["kind"] == "概念题" and r["kb_rank"])
        first = sum(1 for r in records if r["kind"] == "概念题" and r["kb_rank"] == 1)
        print(f"概念题知识层命中：{hit}/{n_kb}（其中第 1 名命中 {first}，"
              f"平均排名 {_avg_rank([r['kb_rank'] for r in records if r['kind'] == '概念题'])}）")
    doc_hit = sum(1 for r in records if r["doc_rank"])
    frag_hit = sum(1 for r in records if r["frag_rank"])
    print(f"原文层命中：{doc_hit}/{len(records)}"
          + (f"（篇章级 {frag_hit}/{len(records)}）" if any(r["frag_rank"] is not None for r in records) else ""))
    missed = [r["qid"] for r in records if not r["kb_rank"] and not r["doc_rank"]]
    print(f"两层都没命中：{missed or '（无）'}")
    print(f"耗时 {time.time() - t0:.1f}s\n")

    if args.save:
        out_dir = ROOT / "notes" / "quiz-results"
        out_dir.mkdir(parents=True, exist_ok=True)
        ts = time.strftime("%Y%m%d-%H%M%S")
        out = out_dir / f"quiz-{args.source}-{ts}.json"
        out.write_text(json.dumps({"seed": args.seed, "n": n, "k": args.k,
                                   "generate": not args.no_generate,
                                   "records": records}, ensure_ascii=False, indent=2),
                       encoding="utf-8")
        print(f"结果已写出 {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
