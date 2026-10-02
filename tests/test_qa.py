"""问答编排验收（假 chat，不依赖 Ollama，可离线跑）。

重点护两条设计承诺：
1. **出处由代码生成** —— 模型只标 `[n]`，明细由本模块拼；少标就是显性地查无出处
2. **材料不足就说不足** —— 空检索不能返回空答案或抛异常
"""
from qa import SYSTEM_PROMPT, Answer, ask, build_context, format_answer
from retrieve import Hit


class FakeChat:
    """记录收到的 system/user，并返回固定答案。"""

    def __init__(self, reply: str = "答案正文 [1]。"):
        self.reply = reply
        self.calls: list[tuple[str, str]] = []

    def chat(self, system: str, user: str) -> str:
        self.calls.append((system, user))
        return self.reply


def _hit(i: int, doc: str = "diary-26.09.12.md", trail: str = "一、今天定了什么事",
         kb: bool = False):
    """造一条命中。`kb=True` 走知识层 metadata（另一个 vault 的条目文件 + `src_file`）。"""
    if kb:
        return Hit(
            chunk_id=f"kb:{i}", text=f"条目原文{i}",
            meta={"doc_type": "kb_entry", "source_file": "一条知识条目.md",
                  "src_file": "diary-26.09.12.md", "heading_path": trail, "date": "2026-09-12"},
            score=0.9 - i * 0.1,
        )
    return Hit(
        chunk_id=f"c{i}",
        text=f"原文{i}",
        meta={"source_file": doc, "heading_path": f"2026-09-12 · 下半程 > {trail}",
              "date": "2026-09-12"},
        score=0.9 - i * 0.1,
    )


# ------------------------------------------------------------------ 材料组装

def test_build_context_numbers_from_one_and_carries_citation():
    ctx = build_context([_hit(1), _hit(2, trail="二、另一半")])
    assert ctx.startswith("[1] 来源：")
    assert "[2] 来源：" in ctx
    assert "一、今天定了什么事" in ctx and "二、另一半" in ctx


def test_system_prompt_forbids_using_model_own_knowledge():
    """个人笔记问答最大的错是拿通用知识糊弄 —— prompt 必须硬约束。"""
    assert "不许用你自己知道的东西补充" in SYSTEM_PROMPT
    assert "材料里没有答案就直说" in SYSTEM_PROMPT


# ------------------------------------------------------------------ 出处

def test_cited_indices_parses_only_bracketed_numbers():
    ans = Answer(question="q", text="第一 [1]，第二 [2][1]，还有个没号的句子。",
                 hits=[_hit(1), _hit(2)])
    assert ans.cited_indices() == [1, 2]


def test_format_answer_lists_only_cited_sources():
    """模型没用到的块不该出现在出处里 —— 少列比多列诚实。"""
    ans = Answer(question="q", text="只根据第一条 [1]。", hits=[_hit(1), _hit(2)])
    out = format_answer(ans)
    assert "[1]" in out and "[2]" not in out


def test_format_answer_flags_missing_citations_instead_of_faking_them():
    """模型一个号都没标时必须显式说明「无出处」，不能装作有引用。"""
    ans = Answer(question="q", text="完全没有编号的一段话。", hits=[_hit(1)])
    assert "没有标编号" in format_answer(ans)


def test_format_answer_marks_layer_by_hit_not_by_position():
    """⚠️ 融合排序后知识层**不再固定在前 n 个** ⇒ 层标签必须来自 `hit.is_kb`，
    不能用位置推（那正是分层拼接时代的写法）。"""
    kb = _hit(0, trail="知识层条目", kb=True)
    src = _hit(1)
    ans = Answer(question="q", text="甲 [1]，乙 [2]。", hits=[src, kb])
    out = format_answer(ans)
    assert out.index("（原文层）") < out.index("（知识层）")
    assert ans.n_kb == 1


def test_ask_numbers_in_given_order_without_reordering():
    """⚠️ 编号必须等于展示顺序 ⇒ `ask` **不得**再把知识层挪到前面。
    实测分层拼接会让黄金集 top-3 从 96% 掉到 64%（见 `retrieve.search_fused`）。"""
    chat = FakeChat("用了原文层 [1]。")
    src = _hit(1)
    kb = _hit(0, trail="知识层条目", kb=True)
    ans = ask("问题", [src, kb], chat)          # 调用方已融合排序，这里原样保留
    assert ans.hits[0] is src and ans.hits[1] is kb
    user = chat.calls[0][1]
    assert user.index("[1] 来源：") < user.index("[2] 来源：")


def test_ask_with_no_hits_returns_actionable_hint_not_empty():
    """检索空时给出可执行的下一步，而不是空串或异常。"""
    ans = ask("问题", [], FakeChat())
    assert "检索没找到相关材料" in ans.text
    assert "src/index.py" in ans.text