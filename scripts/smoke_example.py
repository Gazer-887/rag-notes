"""示例冒烟：用合成语料跑通全链路 + 畸形输入鲁棒性矩阵。

## 为什么要有这个脚本

README 承诺「下载即用」。但**别人的笔记本系统很可能**：
文件名不叫 `diary-26.09.09.md` / 全是纯文本没有 H1 H2 / 有一篇是空的 /
单行超长 / 带 emoji。**这些坑只有真跑一遍才会撞到**，撞到时是陌生人撞到的。

⇒ 本脚本分两段：
1. **正向**：合成语料 → 切块 → 入库 → 检索 → 问答（真实 embedding + 真实模型）
2. **反向**：畸形输入矩阵，逐个看是「优雅降级」还是「崩」

判定标准：**任何一个 case 抛异常 = 缺陷**（降级可以，静默丢内容不行）。

用法：
    python scripts/smoke_example.py              # 全部
    python scripts/smoke_example.py --robust     # 只跑畸形矩阵（快，不调生成模型）
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
import traceback
from pathlib import Path

for _k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
    os.environ.pop(_k, None)
os.environ["NO_PROXY"] = "*"

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

SYNTH = ROOT / "resources" / "synth_corpus"

# 畸形输入矩阵：(用例名, 文件名, 内容)
CASES: list[tuple[str, str, str]] = [
    ("空文件", "empty.md", ""),
    ("只有空白", "blank.md", "\n\n   \n"),
    ("纯文本无任何标题", "plain.md", "这是一段没有任何 markdown 标题的普通文字。"
                                    "它应该被当成一个块收进去，而不是被丢掉。\n"),
    ("单行超长无换行", "oneline.md", "很长的句子。" * 3000),
    ("文件名不含日期", "notes-about-life.md", "# 标题\n\n今天想了想人的记忆这件事。\n"),
    ("只有 H1 没有 H2", "h1only.md", "# 一篇只有一个 H1 的笔记\n\n正文在这里。\n"),
    ("标题层级跳跃 H1→H3", "skip.md", "# 顶层\n\n正文\n\n### 直接跳到 H3\n\n更深的内容。\n"),
    ("含 emoji 与特殊字符", "emoji.md", "# 标题 🎯\n\n**重点**：`code` |表格| #号 > 引用\n"),
    ("含 YAML frontmatter", "fm.md", "---\ntitle: 带前言\ntags: [a, b]\n---\n\n# 正文\n\n内容。\n"),
    ("含代码块与表格", "rich.md", "# 标题\n\n```python\nprint('hi')\n```\n\n| a | b |\n|---|---|\n| 1 | 2 |\n"),
    ("含 HTML 注释", "html.md", "# 标题\n\n<!-- 注释 -->\n\n正文。\n"),
]


def case_chunks(name: str, filename: str, content: str, tmp: Path):
    """跑一个畸形 case，返回 (块数, 是否抛异常, 错误摘要)。"""
    from ingest import load_corpus

    d = tmp / f"case_{abs(hash(name))}"
    d.mkdir(parents=True, exist_ok=True)
    (d / filename).write_text(content, encoding="utf-8")
    try:
        chunks = load_corpus(d, source_project="smoke")
        text = "".join(c.text for c in chunks)
        return len(chunks), None, text
    except Exception as exc:                      # noqa: BLE001 — 这里就是要捕获任何异常
        return 0, f"{type(exc).__name__}: {exc}", traceback.format_exc(limit=3)


def run_robust(tmp: Path) -> int:
    print("## 反向 · 畸形输入矩阵（判定：抛异常 = 缺陷）\n")
    print(f"| 用例 | 块数 | 判 |")
    print("|---|---:|---|")
    bad = 0
    for name, fn, content in CASES:
        n, err, _ = case_chunks(name, fn, content, tmp)
        if err:
            bad += 1
            print(f"| {name} | 0 | ❌ **{err}** |")
        else:
            note = ""
            if name in ("空文件", "只有空白") and n == 0:
                note = "（合理：空内容无块可切）"
            print(f"| {name} | {n} | ✅{note} |")
    print()
    if bad:
        print(f"❌ {bad} 个 case 抛异常 —— 这些会让陌生人的入库直接失败\n")
    else:
        print("✅ 全部 case 未抛异常\n")
    return bad


def run_happy(tmp: Path) -> int:
    """正向：合成语料 → 入库 → 检索 → 问答（真实模型）。"""
    import chromadb
    from chromadb.config import Settings
    from embed import OllamaEmbedder
    from index import open_collection, upsert_chunks
    from ingest import load_corpus
    from llm import OllamaChat, ensure_service
    from qa import ask, format_answer
    from retrieve import search

    print("## 正向 · 合成语料全链路\n")
    ensure_service()          # 服务不常驻，先探（llm.ensure_service）
    files = sorted(SYNTH.glob("*.md"))
    print(f"语料：{len(files)} 篇合成示例（`resources/synth_corpus/`，不含任何私人内容）")
    for f in files:
        print(f"  - {f.name}")
    if not files:
        print("❌ 找不到合成语料")
        return 1

    chunks = load_corpus(SYNTH, source_project="example")
    print(f"\n① 切块：{len(chunks)} 块")
    if not chunks:
        print("❌ 切不出块")
        return 1

    db = tmp / "chroma"
    col = open_collection(db)
    emb = OllamaEmbedder()
    n = upsert_chunks(col, chunks, emb)
    print(f"② 入库：{n} 块 → {db.name}")

    q = "这些示例语料讲的是什么主题？"
    hits = search(col, emb, q, k=3)
    print(f"③ 检索「{q}」→ {len(hits)} 命中")
    for i, h in enumerate(hits, 1):
        print(f"   [{i}] 相似 {h.score:.3f}  {Path(h.source_file).name} › {h.trail[:40]}")

    if not hits:
        print("❌ 检索不到 —— 链路断了")
        return 1

    chat = OllamaChat()
    ans = ask(q, hits, chat)
    print("\n④ 问答：")
    for line in format_answer(ans).splitlines():
        print("   " + line)
    print("\n✅ 全链路通（切块 → 入库 → 检索 → 生成 → 出处）")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--robust", action="store_true", help="只跑畸形矩阵（不调生成模型）")
    args = ap.parse_args()

    # ⚠️ 不用 `TemporaryDirectory` 上下文：它在 `__exit__` 里 rmtree 且**不忽略错误**，
    #   而 Chroma 的 Rust 核心仍持有 SQLite 文件句柄（Python 侧无 close 可调）
    #   ⇒ Windows 上必然抛 `PermissionError`。实测踩到过一次。
    #   改用手动 mkdtemp + `ignore_errors=True`：清理失败不该让检查失败，
    #   但要**如实告知留下了什么**，否则会以为清干净了。
    tmp = Path(tempfile.mkdtemp(prefix="smoke-"))
    try:
        rc = 0
        if not args.robust:
            try:
                rc |= run_happy(tmp)
            except SystemExit:
                raise
            except Exception:                  # noqa: BLE001
                print("❌ 正向链路抛异常：")
                traceback.print_exc()
                rc |= 1
            print("\n" + "=" * 70 + "\n")
        rc |= run_robust(tmp)
        return rc
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        if tmp.exists():
            print(f"ℹ️ 临时目录未清空（Chroma 在 Windows 上仍持有数据库文件句柄）：{tmp}")
            print("   可手动删除；不影响检查结论。")


if __name__ == "__main__":
    raise SystemExit(main())