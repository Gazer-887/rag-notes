"""BM25 关键词检索（裸写，零依赖）—— 混合检索的「精确」那一路。

## 为什么需要它（2026-10-13 定案，P2 提前）

向量检索（qwen3-embedding）擅长语义相近，但对**缩写与技术名词的精确匹配**偏弱：
「CSP」「MIMO」「exit 0」这类查询，字面一致就是最强信号，而语义向量可能被
拼写相近的词带偏（`auth` vs `author`）。BM25 补的正是这一路。

业界佐证：Hindsight（Vectorize.io，MIT，3617 commits）的 TEMPR 四路检索里，
BM25 与语义向量并列成两路，RRF 融合 —— 方向一致，见 `NOTEBOOK/decisions/004`
的雷达备注与本项目 P2 计划。

## 中文分词：bigram，不引 jieba

中文没有空格，直接按整句算 tf 不可行。三个选项：

| 方案 | 代价 | 效果 |
|---|---|---|
| jieba 分词 | 引一个依赖 + 词典维护 | 好 |
| 单字（unigram） | 零成本 | 太碎，「构」和「构」都算命中 |
| **bigram（本方案）** | **零成本** | 二字滑动窗，Elasticsearch 的 CJK analyzer 同款思路 |

bigram 对中英混排（本项目语料特征：术语缩写满天飞）鲁棒：
「用 CDP 模拟真人」→ `用 / cdp / 模拟 / 拟真 / 真人`。
查询「模拟真人」→ bigram `模拟/拟真/真人` 与原文三项全中。

## 与向量的融合在 retrieve.HybridRetriever（RRF）

BM25 分与向量相似度**量纲不同，绝不能直接相加** —— 跨层拼接的教训
（`decisions/006` §7.3）在路内同样成立：两路只能用**排名**融合（RRF）。
"""
from __future__ import annotations

import math
import re
from collections import Counter

_CJK_SEG = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]+")
_WORD = re.compile(r"[a-z0-9_]+")

# 标准 BM25 参数（Robertson & Zaragoza 原论文取值，工业界默认）
DEFAULT_K1 = 1.5
DEFAULT_B = 0.75


def tokenize(text: str) -> list[str]:
    """中英混合分词：中文连续段切 **bigram**，英文/数字按词，标点丢弃。

    「用 CDP 模拟真人」→ ['用', 'cdp', '模拟', '拟真', '真人']
    单字段名（`auth`）按词保留，不会被切碎。
    """
    text = (text or "").lower()
    tokens: list[str] = []
    for seg in re.split(r"([\u4e00-\u9fff\u3400-\u4dbf]+)", text):
        if not seg:
            continue
        if _CJK_SEG.fullmatch(seg):
            if len(seg) == 1:
                tokens.append(seg)          # 单字成段（如「的」）保底
            else:
                tokens.extend(seg[i : i + 2] for i in range(len(seg) - 1))
        else:
            tokens.extend(_WORD.findall(seg))
    return tokens


class BM25Index:
    """内存 BM25 索引。`build` 一次，`search` 多次（查询不碰语料）。

    规模假设：本项目原文层 1070 块 / 知识层 277 条 ⇒ 全量内存索引构建
    秒级完成；语料涨到万级也只需一次构建（检索进程启动时）。
    """

    def __init__(self, k1: float = DEFAULT_K1, b: float = DEFAULT_B):
        self.k1, self.b = k1, b
        self._tokens: list[list[str]] = []
        self._ids: list[str] = []
        self._df: Counter = Counter()
        self._dl: list[int] = []
        self._avgdl: float = 0.0

    # ------------------------------------------------------------------ 构建

    def build(self, ids: list[str], docs: list[str]) -> "BM25Index":
        if len(ids) != len(docs):
            raise ValueError("ids 与 docs 长度不一致")
        self._ids = list(ids)
        self._tokens = []
        self._df = Counter()
        self._dl = []
        for doc in docs:
            toks = tokenize(doc)
            self._tokens.append(toks)
            self._dl.append(len(toks))
            for t in set(toks):                 # df 按文档计，一篇里出现十次也只算一次
                self._df[t] += 1
        self._avgdl = sum(self._dl) / len(self._dl) if self._dl else 0.0
        return self

    def __len__(self) -> int:
        return len(self._ids)

    # ------------------------------------------------------------------ 检索

    def _idf(self, term: str) -> float:
        """非负 idf（+1 平滑）。查询词不在语料时该项 tf=0，不会造成干扰。"""
        n = len(self._ids)
        df = self._df.get(term, 0)
        return math.log(1.0 + (n - df + 0.5) / (df + 0.5))

    def search(self, query: str, k: int = 20) -> list[tuple[str, float]]:
        """返回 `[(chunk_id, score)]`，按分数降序。查询词去重（重复词不双倍计分）。"""
        if not self._ids or self._avgdl <= 0:
            return []
        q_terms = set(tokenize(query))
        if not q_terms:
            return []
        scores: list[tuple[str, float]] = []
        for idx, toks in enumerate(self._tokens):
            if not toks:
                continue
            tf = Counter(toks)
            dl = self._dl[idx]
            norm = self.k1 * (1.0 - self.b + self.b * dl / self._avgdl)
            s = 0.0
            for t in q_terms:
                f = tf.get(t, 0)
                if f:
                    s += self._idf(t) * f * (self.k1 + 1.0) / (f + norm)
            if s > 0.0:
                scores.append((self._ids[idx], s))
        scores.sort(key=lambda x: -x[1])
        return scores[:k]
