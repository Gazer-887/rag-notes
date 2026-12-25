"""入库边界校验：扫入库文件里的私人痕迹（AGENTS.md 红线 + decisions/003）。

## 为什么需要这个脚本

2026-10-02 手工扫出 4 处漏网（prompt 里写死项目名、脚本写死绝对路径、
快照目录写死具体日期）。手工改完只是**当下干净**，下一个人加一行
`SRC = Path("D:/xxx")` 就又是新的漏网。

⇒ **把红线变成可执行的检查**，让「私人痕迹」有 CI 一样的存在。

## 判定原则（重要）

- **只扫入库文件**（会随仓库分发的那些）。`notes/` `PLAN/` `NOTEBOOK/`
  `DIARY/` `.workbuddy*` 本来就 gitignored —— 那里写什么都行，那是私人笔记区。
- **每条豁免都要写理由**，且理由必须落在 `ALLOW` 里（`文件路径 → {模式名: 理由}`）。
  没有理由的命中一律算违规 —— 豁免本身也要被审。
- 退出码非 0 = 有违规，可直接接 `pre-commit`。

用法：
    python scripts/check_no_private_traces.py            # 扫，报错退出
    python scripts/check_no_private_traces.py --list     # 顺带列出命中明细
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# 入库文件范围（AGENTS.md「入库边界」节）
SCAN_GLOBS = [
    "src/*.py", "scripts/*.py", "tests/*.py", "docs/**/*.md",
    "resources/**/*.md", "wenqu.config.example.json",
    "README.md", "AGENTS.md", "requirements.txt", ".gitignore", "LICENSE",
]

PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("盘符绝对路径", re.compile(r"\b[A-Za-z]:[\\/]")),
    ("用户名路径", re.compile(r"[A-Za-z]:[\\/]Users[\\/]")),
    ("私人项目代号", re.compile(r"九十里路|jiushililu", re.I)),
    ("带日期的快照目录", re.compile(r"snapshot-\d{4}-\d{2}-\d{2}")),
    ("邮箱地址", re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")),
    ("本机外部库路径", re.compile(r"NormsVault|ApiVault|Workbuddy-ai|workbuddy-ai")),
]

# 豁免：`相对路径 → {模式名: 理由}`。**没有理由不算豁免。**
ALLOW: dict[str, dict[str, str]] = {
    "scripts/check_no_private_traces.py": {
        "私人项目代号": "本脚本自身要检测这些词，必须出现在模式表里",
        "盘符绝对路径": "本脚本的检测示例中出现 `[A-Za-z]:[\\/]` 字面量",
        "用户名路径": "同上",
        "本机外部库路径": "同上",
    },
    ".gitignore": {
        "本机外部库路径": "`.workbuddy-ai/` 是**排除规则**：必须写出目录名才拦得住，"
                          "而目录名本身不含任何私人信息（私人信息在目录**里面**，已整目录排除）",
    },
    "scripts/cleanup_shell_debris.py": {
        "本机外部库路径": "同上：该脚本专门清理本机工具目录造出的残骸，"
                          "白名单里必须列出这些目录名",
    },
    "AGENTS.md": {
        "本机外部库路径": "「不入库」清单里必须写出目录名才拦得住；"
                          "目录名不含私人信息（私人信息在目录**里面**，已整目录排除）",
    },
}


def scan() -> list[tuple[str, int, str, str]]:
    """返回 [(文件, 行号, 模式名, 该行内容)]。"""
    hits: list[tuple[str, int, str, str]] = []
    files: list[Path] = []
    for g in SCAN_GLOBS:
        files.extend(sorted(ROOT.glob(g)))

    for f in files:
        rel = f.relative_to(ROOT).as_posix()
        allow = ALLOW.get(rel, {})
        try:
            lines = f.read_text(encoding="utf-8").splitlines()
        except UnicodeDecodeError:
            continue
        for i, line in enumerate(lines, 1):
            for name, pat in PATTERNS:
                if pat.search(line) and name not in allow:
                    hits.append((rel, i, name, line.strip()[:110]))
    return hits


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true", help="打印命中明细")
    args = ap.parse_args()

    hits = scan()
    n_files = sum(1 for g in SCAN_GLOBS for _ in ROOT.glob(g))

    if not hits:
        print(f"✅ 私人痕迹检查通过（扫了 {n_files} 个入库文件 / {len(PATTERNS)} 类模式）")
        return 0

    print(f"❌ 发现 {len(hits)} 处疑似私人痕迹（入库边界见 AGENTS.md「入库边界」节）\n")
    by_file: dict[str, list] = {}
    for rel, ln, name, text in hits:
        by_file.setdefault(rel, []).append((ln, name, text))
    for rel, lst in by_file.items():
        print(f"{rel}")
        for ln, name, text in lst:
            print(f"  {ln:>4}  [{name}]  {text}")
        print()

    if args.list:
        return 1
    print("处置建议：")
    print("  ① 代码里的路径/项目名 → 抽成参数或环境变量（见 scripts/build_kb_entries.py 的做法）")
    print("  ② 文档里确实需要提到的 → 在本文件 ALLOW 里登记，**并写明理由**")
    print("  ③ 拿不准的先问用户 —— 这是对外公开文件，改错了是把私人信息发出去")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())