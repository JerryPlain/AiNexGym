#!/usr/bin/env python
"""Copy the README section "What changed from v1 to v2" into the web page, as HTML with KaTeX math.

The README is the source; the page (``docs/index.html``) gets the same text between its
``<!-- fixes:start -->`` and ``<!-- fixes:end -->`` markers. Handles the markdown used in that
section: headings, paragraphs, tables, ```math blocks and inline $`...`$ math.

    python scripts/build_page_section.py
"""
from __future__ import annotations

import argparse
import html
import re
from pathlib import Path

REPO = "https://github.com/JerryPlain/AiNexGym/blob/main/"
START, END = "<!-- fixes:start -->", "<!-- fixes:end -->"


def slug(title: str) -> str:
    """GitHub's heading anchor, so the README's links work on the page too."""
    return re.sub(r"[^\w\- ]", "", title.lower()).strip().replace(" ", "-")


def inline(text: str) -> str:
    maths: list[str] = []

    def keep(m: re.Match) -> str:
        maths.append(m.group(1))
        return f"\x00{len(maths) - 1}\x00"

    def code(m: re.Match) -> str:
        c = m.group(1)
        return f'<a href="{REPO}{c}"><code>{c}</code></a>' if c.startswith("scripts/") else f"<code>{c}</code>"

    text = re.sub(r"\$`(.*?)`\$", keep, text)
    text = re.sub(r"`([^`]+)`", code, text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"<i>\1</i>", text)
    text = re.sub(r"\[([^\]]+)\]\((#[^)]+)\)", r'<a href="\2">\1</a>', text)
    return re.sub(r"\x00(\d+)\x00", lambda m: "\\(" + html.escape(maths[int(m.group(1))], quote=False) + "\\)", text)


def table(rows: list[str]) -> str:
    def cells(row: str) -> list[str]:
        return [c.strip() for c in row.strip().strip("|").split("|")]

    head, body = cells(rows[0]), [cells(r) for r in rows[2:]]
    cls = ' class="overview"' if head[1] == "dimension" else ""
    out = [f"<table{cls}><thead><tr>" + "".join(f"<th>{inline(c)}</th>" for c in head) + "</tr></thead><tbody>"]
    out += ["<tr>" + "".join(f"<td>{inline(c)}</td>" for c in r) + "</tr>" for r in body]
    return "\n".join(out) + "</tbody></table>"


def convert(lines: list[str]) -> list[str]:
    out, i = [], 1                                     # line 0 is the "## ..." heading: the page has its own
    while i < len(lines):
        line = lines[i]
        if not line.strip():
            i += 1
        elif line.startswith("### "):
            title = line[4:]
            letter, rest = title.split(". ", 1)
            head, sub = rest.split(": ", 1)
            out.append(f'<h3 id="{slug(title)}"><span class="dim">{letter}</span>{head}<span class="sub">{sub}</span></h3>')
            i += 1
        elif line.startswith("```math"):
            j = lines.index("```", i + 1)
            out.append('<div class="eq">\\[' + html.escape("\n".join(lines[i + 1:j]), quote=False) + "\\]</div>")
            i = j + 1
        elif line.startswith("|"):
            j = i
            while j < len(lines) and lines[j].startswith("|"):
                j += 1
            out.append(table(lines[i:j]))
            i = j
        else:
            j = i
            while j < len(lines) and lines[j].strip() and not lines[j].startswith(("|", "```", "### ")):
                j += 1
            text = inline(" ".join(lines[i:j]))
            cls = {"<i>Evidence.</i>": "evidence", "Notation": "note", "v1 tracked": "lead"}
            kind = next((v for k, v in cls.items() if text.startswith(k)), None)
            out.append(f'<p class="{kind}">{text}</p>' if kind else f"<p>{text}</p>")
            i = j
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--readme", type=Path, default=Path("README.md"))
    ap.add_argument("--page", type=Path, default=Path("docs/index.html"))
    args = ap.parse_args()
    readme = args.readme.read_text()
    section = readme[readme.index("## What changed from v1 to v2"):readme.index("\n## ", readme.index("### A."))]
    blocks = convert(section.strip().split("\n"))
    page = args.page.read_text()
    a, b = page.index(START), page.index(END)
    args.page.write_text(page[:a] + START + "\n" + "\n".join(blocks) + "\n    " + page[b:])
    print(f"wrote {len(blocks)} blocks into {args.page}")


if __name__ == "__main__":
    main()
