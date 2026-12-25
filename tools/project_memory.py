#!/usr/bin/env python3
"""Inspect repository memory without changing files, fetching or launching Isaac."""
import argparse
from pathlib import Path
import re
import subprocess
import sys
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
MEMORY = ROOT / "docs" / "memory"
REQUIRED = [
    ROOT / "AGENTS.md",
    ROOT / "PROJECT_HANDOFF.md",
    MEMORY / "README.md",
    MEMORY / "DECISIONS.md",
    MEMORY / "VALIDATION.md",
    MEMORY / "SESSION_TEMPLATE.md",
]
LINK = re.compile(r"(?<!!)\[[^\]\n]*\]\(([^)\n]+)\)")


def git(*args):
    result = subprocess.run(
        ["git", "-C", str(ROOT), *args],
        capture_output=True, text=True, timeout=10,
    )
    if result.returncode:
        return result.stderr.strip() or "(无匹配项)"
    return result.stdout.strip() or "(无)"


def status():
    print("仓库", ROOT)
    print("\n本地分支与工作树")
    print(git("status", "--short", "--branch"))
    print("\n当前 HEAD")
    print(git("log", "-1", "--format=%h %cs %s"))
    print("\n相对于本地 upstream 引用的 ahead / behind")
    print(git("rev-list", "--left-right", "--count", "HEAD...@{upstream}"))
    print("以上没有联网核验 GitHub。")
    print("\n记忆入口")
    for path in REQUIRED:
        print(("存在" if path.is_file() else "缺失"), path.relative_to(ROOT))
    bundle = "isaac-training/dist/NavRL-IsaacSim-5.1.0.zip"
    print("\n训练压缩包", "本地存在" if (ROOT / bundle).is_file() else "本地不存在")
    print(git("check-ignore", "-v", bundle))


def check():
    errors = []
    for path in REQUIRED:
        if not path.is_file():
            errors.append("缺失文件 " + str(path.relative_to(ROOT)))
    if not (MEMORY / "sessions").is_dir():
        errors.append("缺失 docs/memory/sessions 目录")
    if not (MEMORY / "archive").is_dir():
        errors.append("缺失 docs/memory/archive 目录")
    # Historical snapshots retain their original relative-path context.
    documents = {p for p in REQUIRED if p.is_file()}
    documents.update(p for p in MEMORY.rglob("*.md") if "archive" not in p.relative_to(MEMORY).parts)
    checked = 0
    for path in sorted(documents):
        source = path.read_text(encoding="utf-8")
        # Examples in fenced code blocks aren't navigation links.
        source = re.sub(r"```.*?```", "", source, flags=re.DOTALL)
        for match in LINK.finditer(source):
            target = match.group(1).strip().strip("<>")
            parsed = urlsplit(target)
            if parsed.scheme or parsed.netloc or not parsed.path:
                continue
            checked += 1
            linked = unquote(parsed.path)
            if Path(linked).is_absolute():
                errors.append(f"{path.relative_to(ROOT)} 含机器专属绝对链接 {linked}")
            elif not (path.parent / linked).exists():
                errors.append(f"{path.relative_to(ROOT)} 链接不存在 {linked}")
    if errors:
        print("\n".join(errors))
        return 1
    print(f"通过，检查 {len(documents)} 个当前记忆文件、{checked} 个本地链接。")
    print("历史归档不纳入链接检查。本检查不验证文字真实性、远端状态或训练效果。")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("status", "check"), nargs="?", default="status")
    args = parser.parse_args()
    try:
        if args.action == "check":
            return check()
        status()
        return 0
    except (OSError, subprocess.TimeoutExpired) as exc:
        print(f"检查未完成 {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
