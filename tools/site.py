"""Build the GitHub Pages site: the interactive programme map and the core ideas.

usage: python -I tools/site.py OUT_DIR
Needs the Markdown package (tools/requirements-site.txt). The pages workflow runs this on every push to main.
"""
import re
import subprocess
import sys
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parent.parent
REPO = "https://github.com/kazulak/Masters"

# Shared by both pages; the map keeps its own styles and gets this bar on top.
NAV_CSS = """
.site{display:flex;flex-wrap:wrap;gap:4px 18px;align-items:center;padding:10px max(4vw,16px);border-bottom:1px solid #26346b;background:#0b1433;font:600 15px/1.4 "Red Hat Text",system-ui,sans-serif}
.site a{color:#a3aed6;text-decoration:none;min-height:44px;display:inline-flex;align-items:center}
.site a:hover{color:#eef1fb;text-decoration:underline}
.site a[aria-current=page]{color:#eef1fb;box-shadow:inset 0 -2px #00a888}
.site .repo{margin-left:auto}
"""


def nav(current: str) -> str:
    links = [("index.html", "Map", "map"), ("core-ideas.html", "Core ideas", "ideas")]
    items = "".join(
        f'<a href="{href}"{" aria-current=page" if key == current else ""}>{label}</a>' for href, label, key in links
    )
    return f'<nav class="site" aria-label="Site">{items}<a class="repo" href="{REPO}">Repository on GitHub</a></nav>'


def github_link(match: re.Match) -> str:
    """Relative links in the Markdown point into the repository; on the site they go to GitHub."""
    path = match.group(1)
    kind = "tree" if path.endswith("/") else "blob"
    return f'href="{REPO}/{kind}/main/{path}"'


def build_map(out: Path) -> None:
    page = out / "index.html"
    subprocess.run([sys.executable, "-I", str(ROOT / "tools" / "connections.py"), "--html", str(page)],
                   check=True, stdout=subprocess.DEVNULL)
    html = page.read_text(encoding="utf-8")
    html = html.replace("</head>", f"<style>{NAV_CSS}</style>\n</head>", 1)
    html = html.replace("<body>\n", f"<body>\n{nav('map')}\n", 1)
    page.write_text(html, encoding="utf-8", newline="\n")


def build_ideas(out: Path) -> None:
    md = markdown.Markdown(extensions=["toc"])
    body = md.convert((ROOT / "CORE-IDEAS.md").read_text(encoding="utf-8"))
    body = re.sub(r'href="(?!https?:|#|mailto:)([^"]+)"', github_link, body)
    sections = [h for top in md.toc_tokens for h in top["children"]]
    toc = "".join(f'<li><a href="#{h["id"]}">{h["name"]}</a></li>' for h in sections)
    template = (ROOT / "tools" / "page-template.html").read_text(encoding="utf-8")
    html = (template.replace("__NAV_CSS__", NAV_CSS).replace("__NAV__", nav("ideas"))
            .replace("__TOC__", toc).replace("__BODY__", body))
    (out / "core-ideas.html").write_text(html, encoding="utf-8", newline="\n")


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    build_map(out)
    build_ideas(out)
    print(f"wrote {out / 'index.html'} and {out / 'core-ideas.html'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
