"""清理 2026-10-02 10:19 那次 shell 事故在项目根目录留下的垃圾文件。

事故经过：一条 `python -c` 内嵌脚本把 `notes/inbox/候选清单-*.md` 的**内容**
当成命令执行，其中的引号被 shell 解释为重定向，于是在项目根目录创建了
大量以句子命名的空文件（以及一个装 shell 报错的 63B 文件）。

安全策略：
- **白名单驱动**：只删「根目录下的普通文件、且不在已知项目文件白名单里」的文件
- 白名单外的目录、以及带已知扩展名的项目文件一律不碰
- 先把清单和大小写成 manifest 备查，再逐个处理
- 默认 **dry-run**，加 `--apply` 才真正移动（移到回收站，不硬删）
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "notes" / "review" / "_清理垃圾文件-manifest.json"

# 项目根目录**应当存在**的文件（不删）
KEEP_FILES = {
    "AGENTS.md", "LICENSE", ".gitignore", "README.md",
    "requirements.txt", ".env", "SOUL.md", "CLAUDE.md",
}
# 明确是项目产物的扩展名（即使不在白名单也不删，避免误伤）
KEEP_SUFFIXES = {
    ".py", ".md", ".json", ".jsonl", ".toml", ".yaml", ".yml",
    ".ini", ".cfg", ".txt", ".lock", ".png", ".jpg", ".html",
}
KEEP_DIRS = {
    "src", "docs", "tests", "scripts", "resources", "PLAN", "NOTEBOOK",
    "DIARY", "notes", ".git", ".workbuddy", ".workbuddy-ai",
    ".pytest_cache", "Oh_My_RAG", "decisions", "__pycache__",
}


def collect() -> list[Path]:
    junk: list[Path] = []
    for p in ROOT.iterdir():
        if not p.is_file():
            continue
        if p.name in KEEP_FILES:
            continue
        if p.name in KEEP_DIRS:
            continue
        if p.suffix.lower() in KEEP_SUFFIXES:
            continue
        junk.append(p)
    return sorted(junk)


def main(argv: list[str]) -> int:
    apply = "--apply" in argv
    junk = collect()

    manifest = {
        "created": "2026-10-02",
        "cause": "shell 把候选清单内容当命令执行，引号触发重定向",
        "action": "move_to_recycle_bin" if apply else "dry_run",
        "count": len(junk),
        "items": [{"name": p.name, "size": p.stat().st_size} for p in junk],
    }
    MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    total = sum(p.stat().st_size for p in junk)
    print(f"识别到 {len(junk)} 个疑似垃圾文件，合计 {total} B")
    print(f"manifest → {MANIFEST.relative_to(ROOT)}")
    for p in junk[:5]:
        print(f"   - {p.name!r} ({p.stat().st_size} B)")
    if len(junk) > 5:
        print(f"   ... 另有 {len(junk) - 5} 个")

    if not apply:
        print("\n[dry-run] 未做任何改动。确认无误后加 --apply 执行（移入回收站）。")
        return 0

    RECYCLE_DIR = Path.home() / ".workbuddy-ai" / "skills" / "secret-leak-response" / "scripts"
    sys.path.insert(0, str(RECYCLE_DIR))
    from recycle import recycle  # type: ignore

    moved = failed = 0
    for p in junk:
        try:
            code = recycle(str(p))
            if code == 0:
                moved += 1
            else:
                failed += 1
                print(f"   ! {p.name!r} 失败 返回码={code}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"   ! {p.name!r} 异常: {exc}")
    print(f"\n完成：recycle 返回 0 的 {moved} 个，非 0 的 {failed} 个")
    # 注意：SHFileOperationW 返回 0 后，os.path.exists() 可能**仍是 True**
    # （Shell 删除有延迟，需等 SHChangeNotify）。别用 exists() 当成功判据，
    # 否则会把「其实删成功了」记成失败——2026-10-02 实测踩过这个坑。
    leftover = [p.name for p in junk if p.exists()]
    print(f"回收站调用后仍存在的文件（可能只是延迟）: {len(leftover)}")
    print("复核请用：python scripts/cleanup_shell_debris.py（应识别到 0 个）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
