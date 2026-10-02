"""问答编排：检索结果 → prompt → 生成带引用的答案。

## 为什么要「材料里没有就说没有」

私人笔记问答最容易出的错是**模型拿通用知识糊弄**：问「我当时为什么用 4096」，
模型可以讲一大段 Ollama 的上下文机制，全对，但没回答问题。
⇒ system prompt 硬约束「只用材料、材料不足明说」，把答案的**可信边界**交给
引用去兜底：每个结论都带 `[n]`，用户一点就知道是从哪句话来的。

## 出处由代码生成，不由模型写

让模型自己写引用会有两个坏处：编号会漂、会漏。
⇒ 句中只让它标 `[n]`（编号由材料清单给定），**出处明细由本模块按 n 拼出来**。
模型少标一个号，那句话就查无出处 —— 错误是**显性的**，不会被漂亮格式盖住。

用法：
    from qa import ask, format_answer

    ans = ask("为什么不能事后补偿？", hits, chat)
    print(format_answer(ans))
"""
from __future__ import annotations

from dataclasses import dataclass, field

from retrieve import Hit

SYSTEM_PROMPT = """你是私人笔记的问答助手。严格遵守这几条：

1. **只用【材料】里的内容回答**，不许用你自己知道的东西补充。你的通用知识在这里是错的，因为这是**别人的笔记**，不是教科书。
2. 每个结论后面标来源编号，如 [1] [2]，编号就是材料清单里的编号。
3. **材料里没有答案就直说「材料里没写到」**，然后可以指出哪几篇可能相关（给编号）。绝对不要猜。
4. 同一篇材料里有多条相关的，都用上。
5. 用简体中文，简洁直接。不复述原文原话，改成自己的话；但保留具体数字、命令、路径等可核对细节。"""

CONTEXT_HEADER = "【材料】"
QUESTION_TAIL = "\n\n【问题】{q}"


@dataclass
class Answer:
    question: str
    text: str
    hits: list[Hit] = field(default_factory=list)
    kb_hits: list[Hit] = field(default_factory=list)

    def cited_indices(self) -> list[int]:
        """从答案文本里解析出实际引用到的编号（用于筛掉没被用到的出处）。"""
        import re
        return sorted({int(m) for m in re.findall(r"\[(\d{1,2})\]", self.text)})


def build_context(hits: list[Hit]) -> str:
    """把命中拼成带编号的材料清单。编号从 1 开始。"""
    blocks = []
    for i, h in enumerate(hits, 1):
        blocks.append(f"[{i}] 来源：{h.label()}\n{h.text.strip()}")
    return "\n\n".join(blocks)


def ask(question: str, hits: list[Hit], chat, kb_hits: list[Hit] | None = None) -> Answer:
    """单层问答。`kb_hits` 若给出则作为知识层材料编在原文层之前。"""
    ordered = list(kb_hits or []) + list(hits)
    if not ordered:
        return Answer(
            question=question,
            text="检索没找到相关材料。可以换个说法，或先确认语料已入库（`python src/index.py <语料目录> data/chroma`）。",
        )
    user = f"{CONTEXT_HEADER}\n{build_context(ordered)}\n{QUESTION_TAIL.format(q=question)}"
    return Answer(question=question, text=chat.chat(SYSTEM_PROMPT, user).strip(),
                  hits=ordered, kb_hits=list(kb_hits or []))


def format_answer(ans: Answer) -> str:
    """答案 + 出处清单（只用答案里真出现过的编号）。"""
    used = set(ans.cited_indices())
    lines = [ans.text.strip(), ""]
    lines.append("出处：" if used else "出处：（答案里没有标编号，视为无出处，需人工核对）")
    for i, h in enumerate(ans.hits, 1):
        if used and i not in used:
            continue
        kind = "知识层" if i <= len(ans.kb_hits) else "原文层"
        lines.append(f"  [{i}]（{kind}）{h.cite()}")
    return "\n".join(lines)