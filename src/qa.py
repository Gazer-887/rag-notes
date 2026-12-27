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

1. **只用【材料】里的内容回答**，不许用你自己知道的东西补充。
   你的通用知识在这里是错的，因为这是**别人的笔记**，不是教科书。
2. 每个结论后面标来源编号，如 [1] [2]，编号就是材料清单里的编号。
3. **材料里没有答案就直说「材料里没写到」**，然后可以指出哪几篇可能相关（给编号）。绝对不要猜。
4. 同一篇材料里有多条相关的，都用上。
5. 用简体中文，简洁直接。不复述原文原话，改成自己的话；但保留具体数字、命令、路径等可核对细节。
6. **语境锚定**：材料是某个人自己写的项目开发笔记。材料里出现的
   「那个软件」「它」「这个项目」**默认指材料里那个项目本身**，不是通用概念。
   用户问「软件是什么」而材料里只有这一个项目时，按「材料里这个项目是什么」理解，
   并在答案开头点明你这样理解了。{project_hint}
7. 若问题问的是**通用概念**（如「什么是 RAG」）而材料里恰好有他的思考，
   优先答**他怎么想的**（那是这个库的价值），而不是教科书定义。
8. **⚠️ 修订表优先级最高**：材料开头如果有「⛔ 已被修订的内容」这类表格，
   那么答案里**凡涉及表中任何条目**（模型名、工具名、路径、数字），一律以该表为准，
   并明确写出「原写法 X 已修订为 Y」。若正文与修订表冲突，**不要沉默地用旧说法**。
   实测：不加这条规则时，模型会无视置顶的修订表，继续引用正文里的过时写法。"""

# 「章节内邻块扩展」（retrieve.HybridRetriever.expand_neighbors）开启时，
# 材料里会出现「（同章节上下文）」段落 —— 它们是某条命中材料的邻近段落，
# **不编号**（不是证据，是上下文）。此规则只在这种段落真出现时才注入，
# 默认路径的 prompt 一字不变。
CTX_LABEL = "（同章节上下文，供参考）"
CTX_RULE = """
9. 材料里标着「（同章节上下文，供参考）」的段落是某条命中材料的**邻近段落**，
   用于补足上下文。引用这类内容时，编号用**它前面最近的那条**带编号材料。"""

# ⚠️ 项目名**不写死在 prompt 里**（AGENTS.md 入库边界：代码不得含私人痕迹）。
# 默认靠第 6 条的泛化措辞 + 材料自身提供的信息（立项类笔记里通常写明了项目名与定位）
# 就够了；确需强调时由调用方注入（`cli.py --project-name`）。
PROJECT_HINT = "\n   本库项目代号是「{name}」，提到它时用这个名字。"

CONTEXT_HEADER = "【材料】"
QUESTION_TAIL = "\n\n【问题】{q}"


@dataclass
class Answer:
    question: str
    text: str
    hits: list[Hit] = field(default_factory=list)

    @property
    def n_kb(self) -> int:
        """结果集里知识层命中的个数（融合排序后可能散落在中间，不是前 n 个）。"""
        return sum(1 for h in self.hits if h.is_kb)

    def cited_indices(self) -> list[int]:
        """从答案文本里解析出实际引用到的编号（用于筛掉没被用到的出处）。"""
        import re
        return sorted({int(m) for m in re.findall(r"\[(\d{1,2})\]", self.text)})


def build_system(project_name: str | None = None, has_ctx: bool = False) -> str:
    """生成 system prompt。`project_name` 为空则不注入项目名（见上方常量区的说明）；
    `has_ctx` 只在材料里真出现「同章节上下文」段落时为真（见 CTX_RULE 的说明）。"""
    hint = PROJECT_HINT.format(name=project_name) if project_name else ""
    prompt = SYSTEM_PROMPT.format(project_hint=hint)
    return prompt + CTX_RULE if has_ctx else prompt


def build_context(hits: list[Hit]) -> str:
    """把命中拼成带编号的材料清单。编号从 1 开始。

    ⚠️ 编号必须**严格等于主块的展示顺序** —— 出处明细按编号回查（`format_answer`），
    顺序错位会让答案指向错误的原文。
    「（同章节上下文）」邻块（`ctx_of` 标记）**不编号** —— 它们是上下文不是证据，
    出处在 `format_answer` 里同样跳过。
    """
    blocks = []
    n = 0
    for h in hits:
        if h.meta.get("ctx_of"):
            blocks.append(f"{CTX_LABEL}\n{h.text.strip()}")
            continue
        n += 1
        blocks.append(f"[{n}] 来源：{h.label()}\n{h.text.strip()}")
    return "\n\n".join(blocks)


def ask(question: str, hits: list[Hit], chat, pinned: list[Hit] | None = None,
        project_name: str | None = None) -> Answer:
    """问答编排。`hits` 已是**融合排序**后的结果（见 `retrieve.search_fused`）。

    `pinned` = **常驻材料**，无条件排在最前且不参与排序（见 `retrieve.find_pinned`
    的实测说明：写进文件里的修订章节召不回来，只有常驻才生效）。
    `project_name` = 可选的项目名注入（默认不注入，避免代码里带私人痕迹）。

    ⚠️ 不再接受「知识层在前」的拼接顺序 —— 编号必须等于结果集的展示顺序，
    否则出处对不上号（实测踩过：分层拼接让指标从 top-3 96% 掉到 64%）。
    """
    ordered = list(pinned or []) + list(hits)
    if not ordered:
        return Answer(
            question=question,
            text="检索没找到相关材料。可以换个说法，或先确认语料已入库"
                 "（`python src/index.py <语料目录> data/chroma`）。",
        )
    has_ctx = any(h.meta.get("ctx_of") for h in ordered)
    user = f"{CONTEXT_HEADER}\n{build_context(ordered)}\n{QUESTION_TAIL.format(q=question)}"
    return Answer(question=question, text=chat.chat(build_system(project_name, has_ctx), user).strip(),
                  hits=ordered)


def format_answer(ans: Answer) -> str:
    """答案 + 出处清单（只用答案里真出现过的编号；上下文邻块不编号、不列出）。"""
    used = set(ans.cited_indices())
    lines = [ans.text.strip(), ""]
    lines.append("出处：" if used else "出处：（答案里没有标编号，视为无出处，需人工核对）")
    num = 0
    for h in ans.hits:
        if h.meta.get("ctx_of"):
            continue
        num += 1
        if used and num not in used:
            continue
        kind = "知识层" if h.is_kb else "原文层"
        lines.append(f"  [{num}]（{kind}）{h.cite()}")
    return "\n".join(lines)