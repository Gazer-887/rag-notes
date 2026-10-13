"""章节内邻块扩展 A/B（生成端对照）—— PageIndex 雷达的轻量变体实验（decisions/004）。

## 为什么需要单独的脚本

邻块扩展**只影响生成端材料** —— 主块序列（判分/编号口径）不受影响
（硬约束见 `tests/test_neighbors.py`），所以 eval_golden 的检索指标对它无感。
要测的是：同一问题、同一模型、同 k，**多了同章节邻块后答案是否更好**。

## 口径

- 题源：黄金集（`--kind` 过滤，默认归因 —— 最可能受益的跨段组合题型）
- 两组：off（当前默认）/ on（+同章节邻块）；同模型、同 k、同常驻材料
- **不变量自检**：两组主块序列必须一致，不一致直接中断（实现 bug）
- 客观代理：材料/答案字符数、引用编号数、**邻块信息进入答案的粗探针**
- 语义好坏以「逐题对照」人工阅读为准（第一轮不做自动判分，诚实标注）

用法：
    python scripts/diag_neighbors.py                 # 归因 6 题
    python scripts/diag_neighbors.py --kind 回忆     # 换题型
    python scripts/diag_neighbors.py --kind 全部 --limit 8
"""
from __future__ import annotations

import argparse
import os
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


def bq(text: str) -> str:
    """多行文本转 markdown 引用。"""
    return "\n".join("> " + ln for ln in text.splitlines())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", default="归因", help="题型过滤：归因 / 回忆 / 事实 / 定位 / 全部")
    ap.add_argument("--limit", type=int, default=0, help="最多跑几题（0 = 不限）")
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--model", default=None)
    ap.add_argument("--out", default=str(ROOT / "PLAN" / "邻块扩展AB-结果.md"))
    args = ap.parse_args()

    import chromadb
    from chromadb.config import Settings
    from embed import OllamaEmbedder
    from llm import DEFAULT_MODEL, OllamaChat, ensure_service
    from qa import ask
    from retrieve import HybridRetriever, find_pinned

    from eval_golden import GOLDEN, parse_golden

    ensure_service("http://127.0.0.1:11434")

    items = parse_golden(GOLDEN)
    if args.kind != "全部":
        items = [it for it in items if it["kind"] == args.kind]
    if args.limit:
        items = items[: args.limit]
    if not items:
        print("没有匹配的题，检查 --kind")
        return 1

    client = chromadb.PersistentClient(path=str(ROOT / "data" / "chroma"),
                                       settings=Settings(anonymized_telemetry=False))
    col = client.get_collection("source_chunks")
    emb = OllamaEmbedder()
    chat = OllamaChat(model=args.model or DEFAULT_MODEL)
    pinned = find_pinned(col, "已被修订", where={"source_project": "terms"})

    r_off = HybridRetriever(client, emb)
    r_on = HybridRetriever(client, emb, expand_neighbors=True)

    # 预热：把嵌入与生成模型都装进显存再开跑 —— 冷启动（服务刚起、模型未驻留）
    # 会让第一次调用拖到分钟级，实测两回首次生成直接 ReadTimeout（600s 上限被打穿）。
    print("预热（吸收冷启动）…", flush=True)
    emb.embed_query("预热")
    chat.chat("你是预检。", "回复 ok 两个字。")
    print("预热完成\n", flush=True)

    lines: list[str] = []

    def w(s: str = "") -> None:
        print(s, flush=True)          # 后台任务 stdout → 中途可见进度
        lines.append(s)

    w("# 章节内邻块扩展 A/B（生成端对照）")
    w()
    w(f"- 题源：黄金集 `{GOLDEN.name}` · 题型 = {args.kind} · {len(items)} 题 · top-k = {args.k}")
    w(f"- 模型：{args.model or DEFAULT_MODEL}（两组同模型同参数，唯一变量 = 同章节邻块开关）")
    w(f"- 时间：{time.strftime('%Y-%m-%d %H:%M')}")
    w()
    w("> 说明：本实验只改**生成端材料**（主块序列与判分口径不变）；"
      "邻块 = 命中原文块同文件 `chunk_index ±1` 的相邻块，不编号、不列出处。")
    w()

    stats = {
        "off": {"mat": 0, "ans": 0, "cite": 0},
        "on": {"mat": 0, "ans": 0, "cite": 0},
    }
    ctx_used_total = 0
    ctx_blocks_total = 0

    for n, it in enumerate(items, 1):
        q = it["question"]
        t0 = time.time()
        h_off = r_off.search(q, k=args.k)
        h_on = r_on.search(q, k=args.k)
        main_off = [h.chunk_id for h in h_off if not h.meta.get("ctx_of")]
        main_on = [h.chunk_id for h in h_on if not h.meta.get("ctx_of")]
        assert main_off == main_on, f"❌ 主块序列不一致（实现 bug）[{it['no']}]"

        a_off = ask(q, h_off, chat, pinned=pinned)
        a_on = ask(q, h_on, chat, pinned=pinned)
        dt = time.time() - t0

        mat_off = sum(len(h.text) for h in h_off)
        mat_on = sum(len(h.text) for h in h_on)
        cit_off = len(set(a_off.cited_indices()))
        cit_on = len(set(a_on.cited_indices()))

        # 粗探针：邻块文本的 30 字片段是否出现在 on 答案里（表明确实在被使用/复述）
        ctx_blocks = [h for h in h_on if h.meta.get("ctx_of")]
        ctx_hit = 0
        ans_txt = a_on.text
        for cb in ctx_blocks:
            t = cb.text.strip()
            for i in range(0, max(1, len(t) - 30), 30):
                seg = t[i:i + 30]
                if len(seg) >= 20 and seg in ans_txt:
                    ctx_hit += 1
                    break
        ctx_blocks_total += len(ctx_blocks)
        ctx_used_total += ctx_hit

        stats["off"]["mat"] += mat_off
        stats["off"]["ans"] += len(a_off.text)
        stats["off"]["cite"] += cit_off
        stats["on"]["mat"] += mat_on
        stats["on"]["ans"] += len(a_on.text)
        stats["on"]["cite"] += cit_on

        print(f"[{n}/{len(items)}] {it['no']} 完成 {dt:.0f}s "
              f"(材料 {len(h_off)}→{len(h_on)} 块 · 答案 {len(a_off.text)}→{len(a_on.text)} 字)",
              flush=True)

        w(f"## {it['no']} [{it['kind']}] {q}")
        w()
        w(f"- 材料：off {len(h_off)} 块 {mat_off} 字 → on {len(h_on)} 块 {mat_on} 字"
          f"（+{len(ctx_blocks)} 邻块）")
        w(f"- 答案：off {len(a_off.text)} 字 / {cit_off} 个引用 → on {len(a_on.text)} 字 / {cit_on} 个引用"
          f" · 耗时 {dt:.0f}s · 邻块入答案探针：{ctx_hit}/{len(ctx_blocks)}")
        w()
        w("**off（当前默认，无邻块）**：")
        w()
        w(bq(a_off.text))
        w()
        w("**on（+同章节邻块）**：")
        w()
        w(bq(a_on.text))
        w()
        if ctx_blocks:
            w("**本组新增的上下文（off 材料里没有的原文）**：")
            for cb in ctx_blocks:
                w(f"- （邻块）{cb.text.strip().replace(chr(10), ' ')[:110]}…")
            w()

    nn = len(items)
    w("## 汇总")
    w()
    w("| 指标（均值/题） | off | on |")
    w("|---|---:|---:|")
    w(f"| 材料字符数 | {stats['off']['mat'] / nn:.0f} | {stats['on']['mat'] / nn:.0f} |")
    w(f"| 答案字符数 | {stats['off']['ans'] / nn:.0f} | {stats['on']['ans'] / nn:.0f} |")
    w(f"| 引用编号数 | {stats['off']['cite'] / nn:.1f} | {stats['on']['cite'] / nn:.1f} |")
    w()
    w(f"- 邻块入答案探针（粗）：{ctx_used_total}/{ctx_blocks_total} 个邻块的文本片段"
      f"出现在 on 答案中（该探针偏保守：只查 30 字连续片段）")
    w()
    w("> ⚠️ **第一轮无自动语义判分** —— 两组答案孰优以「逐题对照」人工阅读为准；"
      "数字（字数/引用数/探针）只是辅助信号。")

    out = Path(args.out)
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\n结果已写出：{out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
