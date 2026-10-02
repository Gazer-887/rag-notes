"""生成给用户定稿用的《待撰写条目清单》。

输入：notes/review/最终条目集-质检后.jsonl（760 条，5 轮审核产物）
输出：notes/review/待撰写条目清单.md
      （加 --prescreen 时改为「待撰写条目清单-预筛版.md」，带 ⛔/⚠️/🔗 标记）

设计要点：
- 按篇分章，条内给 **编号 + 类型 + 候选句 + 出处小节**，用户照着扫即可
- 编号沿用全局稳定主键 `篇#序号`，勾选后可直接回写 kb_entries
- 篇首列出该篇容易踩的类型分布，便于集中处理
- 只读、不写回任何已有产物

`--prescreen` 读取 `预筛建议.jsonl`（scripts/prescreen_noise.py）与
`预筛-同义簇.json`（scripts/prescreen_dupes.py），给每条加机器标记：

| 标记 | 含义 | 该怎么做 |
|---|---|---|
| ⛔ | 机器判「建议删除」（仅身份信息 / 截断到不成句 / 裸清单项） | 确认后可从定稿清单排除 |
| ⚠️ | 有可疑信号（弱留 + 极短 / 贴合度低） | **优先复核**，机器不下结论 |
| 🔗 | 疑似与其它条同义 | 看 `预筛-同义簇.md`，真同义就只写一条 |

⚠️ 机器**不删任何东西**（形态规则在本语料上已被实测证伪，详见 `预筛报告.md`）。
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REVIEW = ROOT / "notes" / "review"
SRC = REVIEW / "最终条目集-质检后.jsonl"
OUT = REVIEW / "待撰写条目清单.md"
OUT_PRESCREEN = REVIEW / "待撰写条目清单-预筛版.md"
PRESCREEN_SRC = REVIEW / "预筛建议.jsonl"
DUPES_SRC = REVIEW / "预筛-同义簇.json"

TOTAL_CAND = 1367
SAMPLED = 200
DROPPED_IN_SAMPLE = 41


def load() -> list[dict]:
    return [json.loads(l) for l in SRC.read_text(encoding="utf-8").splitlines() if l.strip()]


def esc(s: str) -> str:
    """Markdown 表格外的安全化：折叠换行，避免破坏编号列表。"""
    return s.replace("\n", " ").strip()


def load_prescreen() -> tuple[dict[str, dict], dict[str, str]]:
    """读机器预筛产物。返回 (id → 预筛字段, id → 同义簇号)。

    缺产物时返回空 dict —— 清单仍能生成，只是没有机器标记（不因此报错）。
    """
    by_id: dict[str, dict] = {}
    if PRESCREEN_SRC.exists():
        for line in PRESCREEN_SRC.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                by_id[r["id"]] = r
    dup_cluster: dict[str, str] = {}
    if DUPES_SRC.exists():
        payload = json.loads(DUPES_SRC.read_text(encoding="utf-8"))
        for c in payload.get("clusters", []):
            for rid in c["ids"]:
                dup_cluster[rid] = str(c["n"])
    return by_id, dup_cluster


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prescreen", action="store_true",
                    help="叠加机器预筛标记（⛔ 建议删 / ⚠️ 待复核 / 🔗 疑似同义）")
    args = ap.parse_args()

    rows = load()
    by_doc: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_doc[r["doc"]].append(r)

    total = len(rows)
    rate = DROPPED_IN_SAMPLE / SAMPLED
    est_noise = round(total * rate)
    types = Counter(r["type"] for r in rows)

    pre: dict[str, dict] = {}
    dup_cluster: dict[str, str] = {}
    out = OUT
    if args.prescreen:
        pre, dup_cluster = load_prescreen()
        out = OUT_PRESCREEN

    def mark_of(r: dict) -> str:
        """机器标记：⛔ 置顶（先删），⚠️ 次之，🔗 附在末尾。"""
        p = pre.get(r["id"], {})
        s = ""
        if p.get("prescreen") == "建议删除":
            s += " ⛔建议删"
        elif p.get("prescreen") == "待复核":
            s += " ⚠️待复核"
        if r["id"] in dup_cluster:
            s += f" 🔗簇{dup_cluster[r['id']]}"
        return s

    def why_of(r: dict) -> str:
        p = pre.get(r["id"], {})
        return "；".join(p.get("reasons", []))

    L: list[str] = []
    L.append(f"# 待撰写条目清单（{total} 条）" + ("· 预筛版" if args.prescreen else ""))
    L.append("")
    L.append(f"来源：**{TOTAL_CAND} 条**模型候选（`qwen3.5:4b` 划重点）经 **5 轮审核**筛选所得。")
    L.append("完整审核过程见 `notes/review/审核报告.md`；逐轮原始产物见同目录 `轮1-*.md` … `轮5-*.md`。")
    L.append("")
    L.append("## 怎么用这份清单")
    L.append("")
    L.append("1. **照着「四类噪声」扫一遍**，命中就划掉。")
    L.append(f"   抽检（200/{total + DROPPED_IN_SAMPLE}，seed=20261002）实测误留率约 {rate:.1%}，")
    L.append(f"   据此外推：这 {total} 条里**预计仍有约 {est_noise} 条**属于下列噪声，需要你手动剔除。")
    L.append("   - **半句碎片**：只有代词 / 没有主语，离开上下文读不懂（如「顺序即正确性」「构造点只留一个」）")
    L.append("   - **裸名词**：只有概念名，没有结论 / 没有做法")
    L.append("   - **项目专有**：目录名、配色、只对这一个项目成立的配置")
    L.append("   - **格言式短句**：读着像金句，但既没判据也没做法")
    L.append("2. **留下的，正文由你写。**")
    L.append("   模型只做了「划重点」——标出可迁移的原文句子。**条目正文是人的活**：")
    L.append("   写清楚它是什么、为什么成立、怎么用。判断「该不该留」比生成正文容易，所以留给你。")
    if args.prescreen:
        n_trash = sum(1 for r in rows if pre.get(r["id"], {}).get("prescreen") == "建议删除")
        n_rev = sum(1 for r in rows if pre.get(r["id"], {}).get("prescreen") == "待复核")
        n_dup = len(dup_cluster)
        L.append("3. **⭐ 本版叠加了机器预筛标记 —— 先扫标记，再扫全文。**")
        L.append("")
        L.append("   | 标记 | 条数 | 机器的判断 | 你该怎么做 |")
        L.append("   |---|---:|---|---|")
        L.append(f"   | ⛔ 建议删 | {n_trash} | 只认**身份信息泄露 / 截断到不成句 / 裸清单项**三类形态 | 扫一眼确认，可直接排除 |")
        L.append(f"   | ⚠️ 待复核 | {n_rev} | 两轮评审都犹豫 + 极短 + 模型贴合度低 | **优先扫这些**，机器不下结论 |")
        L.append(f"   | 🔗 疑似同义 | {n_dup} | 与其它条像同一个知识点 | 看 `预筛-同义簇.md`，真同义就只写一条 |")
        L.append("")
        L.append("   ⚠️ **⛔ 是建议不是命令，⚠️ 里有精品条目**（实测：待复核里混着")
        L.append("   「永远不要在 `CLAUDE.md` 里写东西，否则两份会漂移」这类强教训）。")
        L.append("   机器删不掉的东西原因见 `预筛报告.md` §判据失效实录 ——")
        L.append("   **形态规则在本语料上已被自己的数据证伪**：47 条「建议删」里 46 条是精品。")
    L.append("3. **写完走 ⑤**：建成 `Oh_My_RAG/` 条目后跑 `kb_entries` 索引（见 `PLAN/恢复快照.md` 队列 ⑤）。")
    L.append("")
    L.append("---")
    L.append("")
    L.append("## 全局分布")
    L.append("")
    L.append(f"- 总量：**{total} 条**（保留率 {total / TOTAL_CAND:.1%}）")
    L.append("- 按类型：" + " / ".join(f"{k} {v}" for k, v in types.most_common()))
    L.append(f"- 裁决来源：强留 {sum(1 for r in rows if r.get('verdict') == '强留')}"
              f" + 弱留 {sum(1 for r in rows if r.get('verdict') == '弱留')}"
              "（弱留 = 两轮意见为「留/疑」之一，**建议优先复核**）")
    L.append(f"- 跨篇归并标记 `merged_from` 的 {sum(1 for r in rows if r.get('merged_from'))} 条："
              "已把疑似重复条目并进主条，**素材保留在主条里没有丢**")
    if args.prescreen:
        pc = Counter(pre.get(r["id"], {}).get("prescreen", "未标") for r in rows)
        L.append(f"- 机器预筛：⛔ 建议删 **{pc.get('建议删除', 0)}** / "
                  f"⚠️ 待复核 **{pc.get('待复核', 0)}** / ✅ 保留 **{pc.get('保留', 0)}**"
                  f"（详见 `预筛报告.md`）")
        L.append(f"- 疑似同义：{len(set(dup_cluster.values()))} 簇 / {len(dup_cluster)} 条"
                  f"（详见 `预筛-同义簇.md`）—— 轮 4 已归并过一轮，**真重复基本清干净了**")
    L.append("")
    L.append("按篇条数：")
    L.append("")
    L.append("| 篇 | 条数 | 类型分布 |")
    L.append("|---|---|---|")
    for doc in sorted(by_doc):
        lst = by_doc[doc]
        tc = Counter(r["type"] for r in lst)
        dist = " ".join(f"{k}{v}" for k, v in tc.most_common())
        L.append(f"| `{doc}` | {len(lst)} | {dist} |")
    L.append("")
    L.append("> 09.12 与 09.21 两篇条数偏高（163 / 80），是当日笔记本身密度大，不是解析异常。")
    L.append("")
    L.append("---")
    L.append("")

    for doc in sorted(by_doc):
        lst = by_doc[doc]
        if args.prescreen:
            # 篇内排序：⛔ 置顶（先删）→ ⚠️ → 正常按原序（review_score 高的在前）
            rank = {"建议删除": 0, "待复核": 1}
            lst = sorted(
                lst,
                key=lambda r: (
                    rank.get(pre.get(r["id"], {}).get("prescreen", "保留"), 2),
                    -pre.get(r["id"], {}).get("review_score", 0),
                ),
            )
        tc = Counter(r["type"] for r in lst)
        L.append(f"## `{doc}` —— {len(lst)} 条")
        L.append("")
        L.append("类型：" + " ".join(f"{k} {v}" for k, v in tc.most_common()))
        L.append("")
        for r in lst:
            mark = ""
            if r.get("verdict") == "弱留":
                mark += " ⚠️弱留"
            if r.get("merged_from"):
                mark += f" 🔗已并{len(r['merged_from'])}条"
            mark += mark_of(r)
            L.append(f"- [ ] `{r['id']}` **[{r['type']}]**{mark}  {esc(r['quote'])}")
            L.append(f"      └ 出处：{esc(r['section'])}")
            why = why_of(r)
            if why:
                L.append(f"      └ 机器理由：{esc(why)}")
        L.append("")

    L.append("---")
    L.append("")
    L.append("## 定稿回写")
    L.append("")
    L.append("扫完后，把保留的 ID 汇总即可进入撰写。建议落到：")
    L.append("")
    L.append("```")
    L.append("notes/review/定稿清单.txt   # 每行一个 ID，如 26.09.09#001")
    L.append("```")
    L.append("")
    if args.prescreen:
        L.append("扫这版清单时：**⛔ 开头的行默认不写**，除非你看完理由决定留下它。")
        L.append("")
    L.append("（本次未生成该文件——等你扫完再写，避免把机器判断当成人定稿。）")
    L.append("")

    out.write_text("\n".join(L), encoding="utf-8")
    print(f"已写出 {out.relative_to(ROOT)}：{total} 条 / {len(by_doc)} 篇 / {out.stat().st_size} B")
    if args.prescreen:
        pc = Counter(pre.get(r["id"], {}).get("prescreen", "未标") for r in rows)
        print(f"机器标记：⛔ {pc.get('建议删除', 0)} / ⚠️ {pc.get('待复核', 0)} / "
              f"✅ {pc.get('保留', 0)}；🔗 {len(dup_cluster)} 条涉簇")
    print(f"外推残余噪声约 {est_noise} 条（误留率 {rate:.1%}）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
