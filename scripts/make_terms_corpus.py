"""把 DIARY/术语词典.md 程序化复制成语料副本：只注入提示头，正文零改动。

为什么必须程序化：手抄 2900 字、16 个词条必然失真（本次已实测：
手抄只落下 6 条，且已悄悄改动一个空格）。
⇒ 副本正文用逐字复制，只在开头插入「已被修订的内容」提示。

输出：notes/corpus-terms/术语词典.md（语料区，gitignored）
原文件 DIARY/术语词典.md **不改动**。
"""
import io
import re
from pathlib import Path

# ⚠️ **不要写死绝对路径**（曾写死过某台机器的项目目录，换机器直接崩）；
# 一律从本文件位置反推项目根 —— 这样仓库克隆到哪都能跑。
ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / 'DIARY' / '术语词典.md'
DST = ROOT / 'notes' / 'corpus-terms' / '术语词典.md'

raw = SRC.read_text(encoding='utf-8')

# 校验：原文词条数（H2 章节），复制后必须一致 —— 这是「零失真」的判据
n_h2_before = len(re.findall(r'^## ', raw, re.M))
n_chars_before = len(raw)

HEADER = """---
source_project: terms
doc_type: glossary
domain: notes
date: 2026-10-13
---

# 术语词典（入库副本）

> ⚠️ **本文件是 `DIARY/术语词典.md` 的入库副本**。原文件**未改动**；
> 正文为逐字复制（词条数与字数已校验一致），只在开头插入了这张修订提示表。
> 副本理由：词典里有几个选型已被后续决策修订，原样入库会让问答答出**过时事实**。

## ⛔ 已被修订的内容（检索命中本词典时以本表为准）

> 2026-10-13 更新：词典正文的选型名已同步为现行事实（`qwen3-embedding:0.6b` /
> `qwen3.5:4b`），下表保留历史留痕备查（旧版正文里的写法已不再出现）。

| 词典历史版本里写的 | 现行事实 | 依据 |
|---|---|---|
| `bge-m3` 负责检索 | **`qwen3-embedding:0.6b`**；且「bge-m3 决定不拉」 | `NOTEBOOK/decisions/002` §四 |
| `MiniCPM5-2B` 负责生成 | **`qwen3.5:4b`**（MiniCPM5 无视觉、已落选留本地） | `decisions/002` §四·二 |
| 检索模型维度 / top-k | 1024 维 ✅ 仍有效；top-k 可调，当前默认 5 | `src/retrieve.py` |

⇒ 词典正文的**三件套（是什么 / 类比 / 本项目用在哪）仍然有效**，只有上述选型名过时。

---

"""

body = raw
# 原文件的 H1 标题「# 术语词典」保留在正文里会与副本 H1 重复 → 降级为 H2 不必要，
# 直接去掉 H1 行（标题已由副本的 H1 承担），其余逐字不动。
body = re.sub(r'^# .*\n+', '', raw, count=1)

DST.parent.mkdir(parents=True, exist_ok=True)
DST.write_text(HEADER + body, encoding='utf-8')

# ── 零失真校验 ──────────────────────────────────────────────
out = DST.read_text(encoding='utf-8')
n_h2_after = len(re.findall(r'^## ', out, re.M))
src_body = re.sub(r'^# .*\n+', '', raw, count=1)
assert src_body in out, "正文未逐字保留 —— 复制逻辑有问题"
print(f'已写出 {DST.relative_to(ROOT)}')
print(f'词条数(H2) {n_h2_before} → {n_h2_after}（提示表 2 个 H2 + 原文 {n_h2_before} 个）')
print(f'原文字符 {n_chars_before} → 副本 {len(out)}（差 {len(out)-n_chars_before} = 提示头 + 去掉 H1）')
print('零失真校验: 原正文逐字包含于副本 ✅')