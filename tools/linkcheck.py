"""Check that relative links in the repo's Markdown files point to files that exist.

    python -I tools/linkcheck.py         exit 1 if any relative link is broken

External links (http:, https:, mailto:) and in-page anchors are skipped, and so is
text inside fenced code blocks. templates/ is skipped: its links are placeholders.
"""
from __future__ import annotations

import re
import sys
import urllib.parse
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SKIP = {".git", "templates", "node_modules", "target", ".lake", "dist-newstyle"}
LINK = re.compile(r"\]\(([^)\s]+)\)")
FENCE = re.compile(r"^(```|~~~).*?^\1", re.S | re.M)


def broken_links() -> tuple[int, list[str]]:
    checked, broken = 0, []
    for md in sorted(ROOT.rglob("*.md")):
        if SKIP & set(md.relative_to(ROOT).parts):
            continue
        text = FENCE.sub("", md.read_text(encoding="utf-8", errors="replace"))
        for match in LINK.finditer(text):
            link = match.group(1)
            if re.match(r"[a-z][a-z0-9+.-]*:", link) or link.startswith("#"):
                continue
            checked += 1
            target = md.parent / urllib.parse.unquote(link.split("#")[0])
            if not target.exists():
                broken.append(f"{md.relative_to(ROOT).as_posix()}: {link}")
    return checked, broken


def main() -> int:
    checked, broken = broken_links()
    for line in broken:
        print(line)
    print(f"checked {checked} relative links, {len(broken)} broken")
    return 1 if broken else 0


if __name__ == "__main__":
    sys.exit(main())
