"""Turn the reader-facing Markdown documents of docs/ into PDF files.

The Markdown files stay the source (they are what GitHub shows and what the team edits);
the PDF copies are for reading and printing. Each document is rendered to HTML with
`mistune` (installed with Jupyter, see requirements.txt) and a print stylesheet, then
printed to PDF by a Chromium browser in headless mode (Microsoft Edge or Google Chrome,
found in their usual Windows, macOS or Linux locations, or given with --browser).

    python scripts/docs_to_pdf.py                 # every document of DOCUMENTS
    python scripts/docs_to_pdf.py docs/demo_guide.md

Links between the documents point to the PDF copies; links inside a document keep
working as PDF links. Re-run the script after editing a document.
"""

import argparse
import html
import re
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import date
from pathlib import Path

import mistune
from mistune.plugins.table import table_in_list

ROOT = Path(__file__).resolve().parents[1]
DOCUMENTS = [ROOT / "docs" / "demo_guide.md", ROOT / "docs" / "data_dictionary.md"]
FOOTER = "NOVA IMS, Enterprise Data Science Bootcamp 2026 · group EDSB26_G19"
# Every submitted deliverable names each student with their number (course, W1)
TEAM = (
    "Davide Corbo (20251702) · Luis Alcaide (20251865) · "
    "Carlota Camarate (20251901) · Libi Goren (20250932)"
)

# Chrome first: on some Windows machines headless Edge exits without writing the file
BROWSERS = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "google-chrome",
    "chromium",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
    "microsoft-edge",
]

CSS = """
@page { size: A4; margin: 18mm 16mm 20mm 16mm; }
html { font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif; font-size: 10.5pt;
       color: #1a1a1a; line-height: 1.45; }
body { margin: 0; }
h1 { font-size: 21pt; margin: 0 0 4pt 0; padding-bottom: 6pt; border-bottom: 2pt solid #333; }
h2 { font-size: 14pt; margin: 18pt 0 6pt 0; padding-bottom: 2pt; border-bottom: 0.6pt solid #999;
     break-after: avoid; }
h3 { font-size: 11.5pt; margin: 12pt 0 4pt 0; break-after: avoid; }
p, li { orphans: 3; widows: 3; }
ul, ol { padding-left: 18pt; }
li { margin: 2pt 0; }
a { color: #0b5394; text-decoration: none; }
code { font-family: Consolas, "SF Mono", Menlo, monospace; font-size: 9pt;
       background: #f2f2f2; padding: 0 2pt; border-radius: 2pt; }
pre { background: #f2f2f2; padding: 6pt 8pt; border-radius: 3pt; font-size: 8.8pt;
      white-space: pre-wrap; break-inside: avoid; }
pre code { background: none; padding: 0; }
table { border-collapse: collapse; width: 100%; margin: 6pt 0 10pt 0; font-size: 8.8pt; }
thead { display: table-header-group; }
tr { break-inside: avoid; }
th { background: #333; color: #fff; text-align: left; font-weight: 600; }
th, td { border: 0.5pt solid #bbb; padding: 3pt 5pt; vertical-align: top; }
tbody tr:nth-child(even) td { background: #f6f6f6; }
td code, th code { font-size: 8.2pt; }
th code { background: none; color: #fff; padding: 0; }
.meta { color: #555; font-size: 9pt; margin: 2pt 0 12pt 0; }
.toc { background: #f6f6f6; border-left: 3pt solid #333; padding: 6pt 10pt; margin: 8pt 0 14pt 0;
       font-size: 9.5pt; }
.toc p { margin: 0 0 3pt 0; font-weight: 600; }
.toc ul { margin: 0; padding-left: 16pt; }
"""

PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>{title}</title>
<style>{css}</style></head>
<body>{header}{toc}{body}</body></html>
"""


def slug(text):
    """GitHub-style anchor of a heading, so that the Markdown links keep working."""
    text = re.sub(r"<[^>]+>", "", html.unescape(text)).strip().lower()
    text = re.sub(r"[^\w\- ]", "", text)
    return text.replace(" ", "-")


class Renderer(mistune.HTMLRenderer):
    """HTML with heading anchors and links to the other documents as PDF."""

    def heading(self, text, level, **attrs):
        return f'<h{level} id="{slug(text)}">{text}</h{level}>\n'

    def codespan(self, text):
        # Allow a line break after "_" so long column names do not squeeze the tables
        return "<code>" + html.escape(text).replace("_", "_<wbr>") + "</code>"

    def link(self, text, url, title=None):
        if re.match(r"^[\w./-]+\.md(#.*)?$", url):
            url = re.sub(r"\.md(?=#|$)", ".pdf", url)
        return super().link(text, url, title)


def to_html(md_path):
    """The printable HTML page of one Markdown document."""
    source = md_path.read_text(encoding="utf-8")
    title_match = re.search(r"^# (.+)$", source, flags=re.M)
    title = title_match.group(1).strip() if title_match else md_path.stem
    body_md = source[title_match.end() :] if title_match else source
    markdown = mistune.create_markdown(
        renderer=Renderer(escape=False),
        plugins=["table", table_in_list, "strikethrough"],
    )
    body = markdown(body_md)
    sections = re.findall(r'<h2 id="([^"]+)">(.+?)</h2>', body)
    toc = ""
    if len(sections) > 3:
        items = "".join(f'<li><a href="#{a}">{t}</a></li>' for a, t in sections)
        toc = f'<nav class="toc"><p>Contents</p><ul>{items}</ul></nav>'
    header = (
        f"<h1>{html.escape(title)}</h1>"
        f'<div class="meta">{FOOTER} · generated {date.today():%Y-%m-%d} from '
        f"<code>{md_path.relative_to(ROOT).as_posix()}</code><br>{TEAM}</div>"
    )
    return PAGE.format(
        title=html.escape(title), css=CSS, header=header, toc=toc, body=body
    )


def find_browser(given):
    """Path of a Chromium browser able to print to PDF."""
    for candidate in ([given] if given else []) + BROWSERS:
        if Path(candidate).exists():
            return candidate
        found = shutil.which(candidate)
        if found:
            return found
    sys.exit("No Edge or Chrome found: pass its path with --browser.")


def print_pdf(browser, html_text, pdf_path):
    """Print one HTML page to `pdf_path` with the headless browser."""
    with tempfile.TemporaryDirectory() as tmp:
        page = Path(tmp) / "page.html"
        page.write_text(html_text, encoding="utf-8")
        subprocess.run(
            [
                browser,
                "--headless=new",
                "--disable-gpu",
                "--no-pdf-header-footer",
                f"--user-data-dir={Path(tmp) / 'profile'}",
                f"--print-to-pdf={pdf_path}",
                page.as_uri(),
            ],
            check=True,
            capture_output=True,
            timeout=120,
        )
        for _ in range(60):  # the browser can return before the file is written
            if pdf_path.exists() and pdf_path.stat().st_size > 0:
                return
            time.sleep(0.5)
        sys.exit(f"{browser} did not write {pdf_path}: try another one with --browser.")


def main():
    """Render every requested document next to its Markdown file."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("documents", nargs="*", type=Path, help="Markdown files")
    parser.add_argument("--browser", help="path of Edge or Chrome")
    args = parser.parse_args()
    browser = find_browser(args.browser)
    for md_path in [p.resolve() for p in args.documents] or DOCUMENTS:
        pdf_path = md_path.with_suffix(".pdf")
        pdf_path.unlink(missing_ok=True)
        print_pdf(browser, to_html(md_path), pdf_path)
        print(f"{pdf_path.relative_to(ROOT)}: {pdf_path.stat().st_size / 1024:.0f} KB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
