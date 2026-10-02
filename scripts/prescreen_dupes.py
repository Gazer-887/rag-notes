"""机器预筛之二：对 760 条待撰写条目做同义簇检测（跨篇重复知识点）。

## 为什么这一件比「删噪声」更值钱

预筛第一版实测证明：形态规则只能安全删 2 条（见 `预筛报告.md` 判据失效实录）。
但**另一类浪费是实打实的** —— 同一个知识点在多篇日记里被不同措辞抽了 N 次，
用户却要写 N 遍。轮 4 已在 841 条上归并过一轮（41 簇 / 净减 40），本脚本对
**归并后的 760 条**再扫一遍，换更低阈值找**漏网的近义表述**。

⚠️ **机器只负责挑出来，不负责判对错**：高相似 ≠ 同义。
前车之鉴（`DIARY/专题-RAG.md` §10.5）：相似度 0.81 的两条其实无关
（「项目定位」vs「项目铁律」）。所以簇只标 🔗 提示，**合并与否由人定**。

## 用法

    python scripts/prescreen_dupes.py                 # 默认阈值 0.84 + 多阈值对照表
    python scripts/prescreen_dupes.py --threshold 0.80
    python scripts/prescreen_dupes.py --skip-embed    # 复用已有向量缓存

## 前置

Ollama 服务在跑（`curl -s --noproxy '*' 127.0.0.1:11434/api/version`），
`qwen3-embedding:0.6b` 在位。脚本内部会清掉代理环境变量
（OpenAI SDK 走 HTTP，代理会拦掉本地 127.0.0.1）。

## 输出

- `notes/review/预筛-同义簇.md`：多阈值对照 + 逐簇明细（待人判）
- `notes/review/预筛-同义簇.json`：簇 → 成员 ID，供清单生成器打 🔗 标记
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# ⚠️ 必须在 import openai 之前清代理：OpenAI SDK 走 HTTP，
#    代理会把到本地 127.0.0.1 的请求也劫走（NORMS §代理配置）
for _k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
    os.environ.pop(_k, None)
os.environ["NO_PROXY"] = "*"
os.environ["no_proxy"] = "*"

ROOT = Path(__file__).resolve().parents[1]
REVIEW = ROOT / "notes" / "review"
SRC = REVIEW / "最终条目集-质检后.jsonl"
OUT_MD = REVIEW / "预筛-同义簇.md"
OUT_JSON = REVIEW / "预筛-同义簇.json"
CACHE = REVIEW / ".embedding-760.npy"

sys.path.insert(0, str(ROOT / "src"))

THRESHOLDS = (0.90, 0.86, 0.84, 0.82, 0.80)


def build_vectors(rows: list[dict], skip_embed: bool) -> "object":
    import numpy as np

    if skip_embed and CACHE.exists():
        print(f"复用向量缓存 {CACHE.relative_to(ROOT)}")
        return np.load(CACHE)

    from embed import OllamaEmbedder

    print(f"算 {len(rows)} 条 embedding（qwen3-embedding:0.6b，约 1~2 分钟）...")
    emb = OllamaEmbedder()
    vecs = np.array(emb.embed_documents([r["quote"] for r in rows]), dtype=np.float32)
    vecs /= np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-9
    np.save(CACHE, vecs)
    print(f"向量已缓存到 {CACHE.relative_to(ROOT)}")
    return vecs


def cluster(rows: list[dict], sim, threshold: float) -> list[list[int]]:
    """并查集：相似度 ≥ 阈值的并到一簇。"""
    parent = list(range(len(rows)))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i in range(len(rows)):
        for j in range(i + 1, len(rows)):
            if sim[i][j] >= threshold:
                a, b = find(i), find(j)
                if a != b:
                    parent[a] = b

    groups: dict[int, list[int]] = {}
    for i in range(len(rows)):
        groups.setdefault(find(i), []).append(i)
    return [v for v in groups.values() if len(v) > 1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--threshold", type=float, default=0.80, help="主阈值（默认 0.80）")
    ap.add_argument("--skip-embed", action="store_true", help="复用向量缓存")
    args = ap.parse_args()

    rows = [json.loads(l) for l in SRC.read_text(encoding="utf-8").splitlines() if l.strip()]
    if not rows:
        print("源文件为空")
        return 1

    vecs = build_vectors(rows, args.skip_embed)
    sim = vecs @ vecs.T

    # 多阈值对照：让「阈值影响多大」变成可看的数字，而不是拍脑袋
    table: list[tuple[float, int, int]] = []
    for th in THRESHOLDS:
        cl = cluster(rows, sim, th)
        table.append((th, len(cl), sum(len(v) for v in cl)))
        print(f"阈值 {th:.2f} → {len(cl):3d} 簇 / {sum(len(v) for v in cl):3d} 条")

    main_clusters = cluster(rows, sim, args.threshold)
    total_tagged = sum(len(v) for v in main_clusters)

    # 落 JSON：供 build_write_list.py 打 🔗 标记
    payload = {
        "threshold": args.threshold,
        "clusters": [
            {
                "n": n,
                "ids": [rows[i]["id"] for i in idxs],
                "docs": sorted({rows[i]["doc"] for i in idxs}),
                "max_sim": round(max(float(sim[i][j])
                                     for a, i in enumerate(idxs)
                                     for j in idxs[a + 1:]), 4),
            }
            for n, idxs in enumerate(sorted(main_clusters, key=len, reverse=True), 1)
        ],
    }
    OUT_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    L: list[str] = []
    L.append(f"# 疑似同义簇 · 机器预聚（阈值 {args.threshold}）")
    L.append("")
    L.append(f"对象：`最终条目集-质检后.jsonl` **{len(rows)} 条**（轮 4 归并后的 760 条）")
    L.append("")
    L.append("## 一 · 阈值对照（阈值影响多大，得是数字不是感觉）")
    L.append("")
    L.append("| 阈值 | 簇数 | 涉及条数 | 若全合并可省 |")
    L.append("|---:|---:|---:|---:|")
    for th, ncl, ntag in table:
        L.append(f"| {th:.2f} | {ncl} | {ntag} | {ntag - ncl} 条 |")
    L.append("")
    L.append(f"> 主阈值取 **{args.threshold}**：轮 4 在 841 条上用 0.86 找出 41 簇 / 净减 40；")
    L.append("> 现在是归并后的 760 条，阈值必须**下调**才找得到漏网的近义表述。")
    L.append("> ⚠️ 阈值越低假阳性越多 —— 轮 4 实测簇级假阳性 14%~20%、**条级 30%~40%**。")
    L.append("> 所以这里**只标 🔗 提示，不合并、不删除**。")
    L.append("")
    L.append(f"## 二 · 逐簇明细（{len(main_clusters)} 簇 / {total_tagged} 条）")
    L.append("")
    L.append("**请逐簇判断**：真同义 → 写**一条**（把各自独有的细节并进去）；不同 → 忽略即可。")
    L.append("跨篇出现的簇（`docs` 多于 1 篇）通常是同一知识点被多次提及，合并收益最高。")
    L.append("")
    for c in payload["clusters"]:
        L.append(f"\n### 簇 {c['n']} · {len(c['ids'])} 条 · 最高相似 {c['max_sim']} · 跨 {len(c['docs'])} 篇")
        L.append("")
        L.append(f"篇：{' / '.join(c['docs'])}")
        L.append("")
        for rid in c["ids"]:
            r = next(x for x in rows if x["id"] == rid)
            q = r["quote"].strip().replace("\n", " ")
            L.append(f"- `{rid}` [{r['type']}] {q}")
    L.append("")
    L.append("## 三 · 复现")
    L.append("")
    L.append("```bash")
    L.append("python scripts/prescreen_dupes.py                  # 默认 0.80")
    L.append("python scripts/prescreen_dupes.py --threshold 0.78  # 更激进（假阳性更多）")
    L.append("python scripts/prescreen_dupes.py --skip-embed     # 复用向量缓存，秒出")
    L.append("```")
    L.append("")
    L.append(f"向量缓存：`.embedding-760.npy`（{len(rows)} × 1024 float32，约 {760*1024*4//1024} KB，gitignored 目录内）")
    L.append("")

    OUT_MD.write_text("\n".join(L), encoding="utf-8")
    print(f"已写出 {OUT_MD.relative_to(ROOT)}（{len(main_clusters)} 簇 / {OUT_MD.stat().st_size} B）")
    print(f"已写出 {OUT_JSON.relative_to(ROOT)}")
    print(f"主阈值 {args.threshold}：{len(main_clusters)} 簇 / {total_tagged} 条 → 若全合并可省约 {total_tagged - len(main_clusters)} 条撰写量")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())