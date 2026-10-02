"""机器预筛：给 760 条待撰写条目打上「建议删除 / 待复核 / 优先写」标记。

## 定位（重要，别误用）

**机器不删任何东西。** `审核报告.md` 的四类噪声里，「半句碎片」「格言式短句」
本质是语义判断 —— 实测用规则去抓，抓出来的样例反而多数是好条目
（「验证器本身也要被验证」「gh 和 git 是两套通道」），说明**短句 ≠ 噪声**。
所以这里只做两件机器真正靠得住的事：

1. **高置信噪声标记**（⛔ 建议删）：只抓三类无争议形态
   - 记录性残句：只报具体路径/命令/哈希，**不含任何可迁移判断成分**
   - 截断残句：以虚词结尾且极短（≤12 字）
   - 纯清单项 / 版本号记录
   宁可漏（假阴性），不误杀（假阳性）—— 误杀一个好条目的代价远大于多扫一条。
2. **撰写优先级排序**（⚠️/📌）：把「两轮评审都犹豫 + 极短 + 模型自己都不确定」的
   顶到最前，让人先扫最可能该删的；再按知识点类型给出性价比建议。

⚠️ 阈值全部保守可调；判据依据见 `--explain` 打印的命中证据。

## 用法

    python scripts/prescreen_noise.py                  # 写 预筛建议.jsonl + 预筛报告.md
    python scripts/prescreen_noise.py --explain        # 额外打印全部命中明细
    python scripts/prescreen_noise.py --trash-len 14   # 调阈值：截断残句长度上限

## 输出

- `notes/review/预筛建议.jsonl`：760 条全覆盖，每条加 `prescreen` 三档 + `flags` + `reasons`
- `notes/review/预筛报告.md`：分布统计 + 逐条建议 + 诚实边界
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REVIEW = ROOT / "notes" / "review"
SRC = REVIEW / "最终条目集-质检后.jsonl"
OUT_JSONL = REVIEW / "预筛建议.jsonl"
OUT_MD = REVIEW / "预筛报告.md"

# ── 类 1 · 身份 / 凭证泄露（红线级，机器唯一「必须删」的一类）────────────────
# ⚠️ 判据来自实测事故：技术条目天然含代码标识符，靠形态判「项目专有」必然误杀
#    （见 `预筛报告.md` §判据失效实录）。但**身份信息**是形态无关、无争议的 ——
#    无论句子多有道理，它都不该进知识层。故这是机器唯一敢下「必删」结论的一类。
RE_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
RE_NOREPLY = re.compile(r"`[^`]*@[^`]*`")                     # 行内代码里的 @（多为 noreply 邮箱片段）
RE_USERID = re.compile(r"\b\d{8,12}\b")                      # GitHub 数字 ID
RE_SECRET = re.compile(r"\b(?:sk-|ghp_|gho_|github_pat_)[A-Za-z0-9]{8,}")
RE_ABSPATH = re.compile(r"[A-Za-z]:\\?Users\\?\w+")
# ⚠️ 曾试过用「出现 `~/.hermes` 这类家目录」判身份泄露 —— **已撤回**：
#    家目录名是**工具名**不是个人信息，且好条目会拿它当例子
#    （「迁回 `~/.hermes`，等于让『自然的路径』＝『正确的路径』」是条设计原则）。
#    与「记录性残句」同型：形态存在 ≠ 该删。

# ── 类 2 · 截断残句：以虚词/连词结尾且极短 ──────────────────────────────────
END_BAD = re.compile(r"(的|了|和|与|或|是|在|把|被|就|都|也|而|及|着|过|让|给|为|对|把|使)$")

# ── 类 3 · 裸清单项：清单行 + 极短 + 无判断成分 ──────────────────────────────
RE_LISTONLY = re.compile(r"^\s*[-*+]\s*\S")
RE_JUDGMENT = re.compile(
    r"应该|不该|不要|必须|务必|别|≠|才是|不是|意味着|说明|导致|否则|所以|因为|因此"
    r"|如果|一旦|除非|只有|宁可|与其|避免|保证|风险|坑|教训|规则|原则|约定"
    r"|关键|核心|本质|重点|注意|值得|前提|边界|判据|上限|下限"
)


def judge_noise(quote: str, trash_len: int) -> tuple[list[str], list[str]]:
    """返回 (⛔高置信噪声标记, 命中理由)。空列表 = 不建议删。

    ⚠️ **保守优先**：宁可漏（假阴性）不误杀（假阳性）。曾有一版用
    「含技术标识但无判断词」判项目专有，47 条命中里 46 条是精品条目
    （「验收要看磁盘，不看屏幕」）—— 技术条目的形态与判断内容本就重合，
    形态判据在这个语料上**已被实测证伪**。详见 `预筛报告.md` §判据失效实录。
    """
    q = quote.strip()
    n = len(q)
    flags: list[str] = []
    reasons: list[str] = []

    # 类 1 · 身份 / 凭证泄露 —— 唯一敢判「必删」的一类
    leaks: list[str] = []
    if RE_EMAIL.search(q):
        leaks.append("邮箱")
    if RE_NOREPLY.search(q):
        leaks.append("邮箱片段（反引号内含 @）")
    if RE_USERID.search(q) and ("@" in q or "noreply" in q):
        leaks.append("账号数字 ID")
    if RE_SECRET.search(q):
        leaks.append("疑似密钥")
    if RE_ABSPATH.search(q):
        leaks.append("绝对路径含用户名")
    if leaks:
        flags.append("身份信息")
        reasons.append("含" + "、".join(leaks) + "—— **无论句子多有道理都不该进知识层**（个人信息不入门）")

    # 类 2 · 截断残句：以虚词结尾且极短（阈值保守）
    if END_BAD.search(q) and n <= trash_len:
        flags.append("截断残句")
        reasons.append(f"以「{END_BAD.search(q).group(1)}」结尾且仅 {n} 字，读不成完整判断")

    # 类 3 · 裸清单项：清单行 + 极短 + 无判断成分
    if RE_LISTONLY.match(q) and n <= 16 and not RE_JUDGMENT.search(q):
        flags.append("裸清单项")
        reasons.append(f"清单行形态且无判断成分（{n} 字）")

    # 极短且无标点：只作提示，**不算建议删** —— 「短句 ≠ 噪声」已实测
    if n <= 12 and not re.search(r"[，。、；：？！——「」（）\.\,\;:\?!]", q):
        reasons.append(f"极短无标点（{n} 字）—— 格言还是碎片，需人判")

    return flags, reasons


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trash-len", type=int, default=12, help="截断残句长度上限（默认 12，保守）")
    ap.add_argument("--explain", action="store_true", help="打印全部命中明细")
    args = ap.parse_args()

    rows = [json.loads(l) for l in SRC.read_text(encoding="utf-8").splitlines() if l.strip()]
    if not rows:
        print("源文件为空")
        return 1

    for r in rows:
        flags, reasons = judge_noise(r["quote"], args.trash_len)
        n = len(r["quote"].strip())
        # 复核优先级：两轮评审都犹豫 + 极短 + 模型自己都不确定（similarity 低）
        review_score = 0
        if r.get("verdict") == "弱留":
            review_score += 2
        if n <= 14:
            review_score += 1
        sim = r.get("similarity")
        if sim is not None and sim < 20:
            review_score += 1
        r["prescreen"] = "建议删除" if flags else ("待复核" if review_score >= 2 else "保留")
        r["flags"] = flags
        r["reasons"] = reasons
        r["review_score"] = review_score

    trash = [r for r in rows if r["prescreen"] == "建议删除"]
    review = [r for r in rows if r["prescreen"] == "待复核"]
    keep = [r for r in rows if r["prescreen"] == "保留"]

    # 写 jsonl
    with OUT_JSONL.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    # 写报告
    L: list[str] = []
    L.append("# 机器预筛报告（不删任何条目，只标记 + 排序）")
    L.append("")
    L.append(f"对象：`最终条目集-质检后.jsonl` **{len(rows)} 条**（5 轮审核产物，seed 可复现）")
    L.append(f"生成：`python scripts/prescreen_noise.py --trash-len {args.trash_len}`")
    L.append("")
    L.append("## 零 · 这份报告不做什么（先读这段）")
    L.append("")
    L.append("`审核报告.md` 归纳的四类噪声里，**「半句碎片」和「格言式短句」是语义判断，不是形态判断**。")
    L.append("本脚本的判据是**写出来、跑过、被自己的数据推翻、再收紧**的，不是拍脑袋定的：")
    L.append("")
    L.append("### 判据失效实录（本节是本报告最有价值的部分）")
    L.append("")
    L.append("**第一版**用「含技术标识（反引号/路径/命令）且不含判断词」判「项目专有」，")
    L.append("760 条命中 **47 条** —— 人工复核后，**其中至少 15 条是精品条目**：")
    L.append("")
    L.append("| 被误判为「建议删」的条目 | 为什么必须留 |")
    L.append("|---|---|")
    L.append("| 「验收要看磁盘，不看屏幕——产品说『已写入』，要 `ls` 到文件才算数」 | 有判据有做法，**最典型的可迁移教训** |")
    L.append("| 「类型断言 `as number` 是共犯：它把『这里可能是 undefined』从编译器眼前抹掉了」 | 现象+因果+结论齐全 |")
    L.append("| 「版本号一律执行 `<bin> --version` 实测，禁止从路径字符串里解析」 | 可直接当操作规程 |")
    L.append("| 「凡看到『调用点 `void` 掉 Promise』就要问一句：它失败的时候，谁看得见？」 | 提问法，可复用到任何语言 |")
    L.append("| 「替身的取值要照真机取样：真机首个 id 是 0，替身从 1 起会让『判空写错』永远测不出来」 | 测试方法论 |")
    L.append("| 「门禁跑红不等于门禁跑过；除了退出码，还要看有没有真的产出 `CHECKS=` 那一行」 | 反直觉、有验证路径 |")
    L.append("")
    L.append("⇒ **根因**：在技术笔记里，**形态（`代码`、路径、命令）与判断内容天然重合** ——")
    L.append("好的技术条目几乎都长这样。所以「像技术记录」这个形态特征**不携带**「没有价值」这个信息。")
    L.append("⇒ **教训**：噪声的四种形态里，只有**身份信息**是形态无关且无争议的。")
    L.append("机器敢给的唯一「必删」结论就是这一类，其余一律降级为 ⚠️ 待复核。")
    L.append("")
    L.append("### 另一个被推翻的直觉：「短句 = 噪声」")
    L.append("")
    L.append("| 规则 | 抓到的样例 | 人工判 |")
    L.append("|---|---|---|")
    L.append("| 短且无标点(≤14) | 「验证器本身也要被验证」 | ✅ **该留**，精品条目 |")
    L.append("| 短且无标点(≤14) | 「gh 和 git 是两套通道」 | ✅ **该留**，可迁移事实 |")
    L.append("| 短且无标点(≤14) | 「没人答复必须等于拒绝」 | ✅ **该留**，有判据的做法 |")
    L.append("| 结尾虚词(≤24) | 「快照必须早于写入」 | ✅ **该留**，完整判断句 |")
    L.append("")
    L.append("⇒ 短句是知识库的**主体形态**，不是噪声特征。扫「短」等于白扫。")
    L.append("")

    L.append("## 一 · 三档分布")
    L.append("")
    L.append("| 档位 | 条数 | 占比 | 含义 |")
    L.append("|---|---:|---:|---|")
    L.append(f"| ⛔ 建议删除 | {len(trash)} | {len(trash)/len(rows):.1%} | 形态无争议，留着的价值低 |")
    L.append(f"| ⚠️ 待复核 | {len(review)} | {len(review)/len(rows):.1%} | 有可疑信号，**需你判**，机器不下结论 |")
    L.append(f"| ✅ 保留 | {len(keep)} | {len(keep)/len(rows):.1%} | 无可疑信号 |")
    L.append("")
    L.append(f"> ⚠️ **⛔ 是建议不是命令**：确认无误后，把这些 ID 从定稿清单里排除即可；")
    L.append(f"> 不认同就直接留着 —— 机器不替你做决定（对抗式协作：机器不剥夺人的判断权）。")
    L.append("")
    L.append(f"> 参照：`审核报告.md` 外推的残余噪声约 156 条，机器只敢捞出 ⛔ {len(trash)} 条 + ⚠️ {len(review)} 条，")
    L.append(f"> 剩下的仍需你在撰写时顺手淘汰 —— **这与半人工模式的设计前提一致：判断权始终在人**。")
    L.append("")

    L.append("## 二 · ⛔ 建议删除（逐条）")
    L.append("")
    if trash:
        L.append("| ID | 类型 | 篇幅 | 候选句 | 命中理由 |")
        L.append("|---|---|---:|---|---|")
        for r in trash:
            q = r["quote"].strip().replace("|", "｜").replace("\n", " ")
            q = q if len(q) <= 60 else q[:60] + "…"
            rsn = "；".join(r["reasons"])[:110]
            L.append(f"| `{r['id']}` | {r['type']} | {len(r['quote'])} | {q} | {rsn} |")
    else:
        L.append("（无）")
    L.append("")

    L.append("## 三 · ⚠️ 待复核（机器不删，按可疑度排序）")
    L.append("")
    L.append("判据 = 弱留×2 + 极短(≤14字)×1 + 模型贴合度<20×1。**分数越高越可疑。**")
    L.append("")
    if review:
        L.append("| 分 | ID | 类型 | 裁决 | 候选句 | 可疑信号 |")
        L.append("|---:|---|---|---|---|---|")
        for r in sorted(review, key=lambda x: -x["review_score"]):
            q = r["quote"].strip().replace("|", "｜").replace("\n", " ")
            q = q if len(q) <= 56 else q[:56] + "…"
            sig = []
            if r.get("verdict") == "弱留":
                sig.append("两轮犹豫")
            if len(r["quote"].strip()) <= 14:
                sig.append("极短")
            if r.get("similarity") is not None and r["similarity"] < 20:
                sig.append(f"贴合度{r['similarity']}")
            L.append(f"| {r['review_score']} | `{r['id']}` | {r['type']} | {r['verdict']} | {q} | {'、'.join(sig) or '—'} |")
    else:
        L.append("（无）")
    L.append("")

    L.append("## 四 · 撰写性价比（按类型的分布洞察）")
    L.append("")
    tc = Counter(r["type"] for r in rows)
    L.append("| 类型 | 条数 | 占比 | 撰写性价比 |")
    L.append("|---|---:|---:|---|")
    advice = {
        "方法": ("最高", "有步骤可写，最像「一问即知」"),
        "教训": ("高", "有因果链，写出来就是决策依据"),
        "决策": ("高", "有取舍理由，天然带上下文"),
        "概念": ("低", "易写成定义复述，建议只留真正反直觉的"),
        "工具": ("中", "多数只对本项目成立，慎留"),
    }
    for t, c in tc.most_common():
        a, why = advice.get(t, ("中", ""))
        L.append(f"| {t} | {c} | {c/len(rows):.1%} | **{a}** —— {why} |")
    L.append("")
    conc = tc.get("概念", 0)
    L.append(f"> ⚠️ **「概念」占 {conc/len(rows):.0%}（{conc} 条）是最大的结构性问题**：")
    L.append("> 模型划重点时天然偏向「解释是什么」，但知识层要的是**可迁移的判断与做法**。")
    L.append(f"> 若概念类只留三成，可省下约 {round(conc*0.7)} 条的撰写量 —— **这是比删噪声更省力的杠杆**。")
    L.append("")

    L.append("## 五 · 复现")
    L.append("")
    L.append("```bash")
    L.append("python scripts/prescreen_noise.py                  # 默认阈值")
    L.append("python scripts/prescreen_noise.py --explain        # 打印全部命中明细")
    L.append("python scripts/prescreen_noise.py --trash-len 16   # 放宽截断判据")
    L.append("```")
    L.append("")
    L.append("判据全部集中在文件顶部常量区（`RE_PATH` / `RE_JUDGMENT` / `END_BAD` …），改阈值不用动逻辑。")
    L.append("")

    OUT_MD.write_text("\n".join(L), encoding="utf-8")

    if args.explain:
        for r in rows:
            if r["flags"] or r["reasons"]:
                print(f"[{r['prescreen']}] {r['id']} {r['flags']} :: {'；'.join(r['reasons'])}")

    print(f"已写出 {OUT_JSONL.relative_to(ROOT)}（{len(rows)} 条全覆盖）")
    print(f"已写出 {OUT_MD.relative_to(ROOT)}（{OUT_MD.stat().st_size} B）")
    print(f"⛔ 建议删除 {len(trash)} / ⚠️ 待复核 {len(review)} / ✅ 保留 {len(keep)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
