#!/usr/bin/env python3
"""Build a single PDF from the book's markdown chapters via headless Chrome."""

import os
import subprocess
import sys
from pathlib import Path

import markdown

ROOT = Path(__file__).parent

# Order matters. BOOK_PLAN.md is the working outline and not part of the book.
ORDER = [
    "preface.md",
    "ch01_why_ggml_exists.md",
    "ch02_workbench.md",
    "ch03_tensors_contexts_graph.md",
    "ch04_memory.md",
    "ch05_gguf.md",
    "ch06_quantization_principles.md",
    "ch07_quant_zoo.md",
    "ch08_writing_new_quant.md",
    "ch09_cpu_backend.md",
    "ch10_simd.md",
    "ch11_beyond_handwritten.md",
    "ch12_backend_abstraction.md",
    "ch13_heterogeneous_backends.md",
    "ch14_flash_attention.md",
    "ch15_profiling_optimization.md",
    "ch16_llama_cpp.md",
    "ch17_ecosystem.md",
    "ch18_industry_comparison.md",
    "ch19_production_lessons.md",
    "ch20_road_ahead.md",
    "appendix_a_c_idioms.md",
    "appendix_b_linalg.md",
    "appendix_c_exotic_targets.md",
    "appendix_d_reading_list.md",
]

CSS = """
@page {
    size: A4;
    margin: 22mm 18mm 22mm 18mm;
    @bottom-center {
        content: counter(page);
        font-family: Georgia, serif;
        font-size: 9pt;
        color: #666;
    }
}

html, body {
    font-family: Georgia, "Times New Roman", serif;
    font-size: 10.5pt;
    line-height: 1.45;
    color: #1a1a1a;
    margin: 0;
    padding: 0;
}

h1 {
    font-family: "Helvetica Neue", Arial, sans-serif;
    font-weight: 700;
    font-size: 22pt;
    margin: 0 0 1em 0;
    page-break-before: always;
    page-break-after: avoid;
    border-bottom: 2px solid #333;
    padding-bottom: 0.3em;
}

/* No page break before the very first heading */
h1:first-of-type {
    page-break-before: auto;
}

h2 {
    font-family: "Helvetica Neue", Arial, sans-serif;
    font-weight: 600;
    font-size: 15pt;
    margin: 1.6em 0 0.6em 0;
    color: #222;
    page-break-after: avoid;
}

h3 {
    font-family: "Helvetica Neue", Arial, sans-serif;
    font-weight: 600;
    font-size: 12pt;
    margin: 1.3em 0 0.4em 0;
    color: #333;
    page-break-after: avoid;
}

h4 {
    font-family: "Helvetica Neue", Arial, sans-serif;
    font-weight: 600;
    font-size: 11pt;
    margin: 1em 0 0.3em 0;
    color: #444;
}

p {
    margin: 0 0 0.7em 0;
    text-align: justify;
    orphans: 3;
    widows: 3;
}

ul, ol {
    margin: 0.4em 0 0.8em 1.4em;
    padding: 0;
}

li {
    margin: 0.15em 0;
}

code {
    font-family: "SF Mono", Menlo, Consolas, monospace;
    font-size: 9.5pt;
    background: #f4f4f4;
    padding: 1px 4px;
    border-radius: 2px;
}

pre {
    font-family: "SF Mono", Menlo, Consolas, monospace;
    font-size: 8.8pt;
    line-height: 1.35;
    background: #f6f7f9;
    border: 1px solid #d0d3d8;
    border-radius: 4px;
    padding: 8pt 10pt;
    overflow-x: auto;
    page-break-inside: avoid;
    margin: 0.7em 0;
    white-space: pre-wrap;
    word-wrap: break-word;
}

pre code {
    background: transparent;
    padding: 0;
    font-size: inherit;
}

blockquote {
    margin: 0.8em 0;
    padding: 0.4em 1em;
    border-left: 3px solid #888;
    background: #fafaf6;
    color: #333;
    page-break-inside: avoid;
}

blockquote p:first-child {
    margin-top: 0;
}
blockquote p:last-child {
    margin-bottom: 0;
}

hr {
    border: 0;
    border-top: 1px solid #ccc;
    margin: 1.6em 0;
}

table {
    border-collapse: collapse;
    margin: 0.8em 0;
    width: 100%;
    font-size: 9.5pt;
    page-break-inside: avoid;
}

th, td {
    border: 1px solid #c0c3c8;
    padding: 4pt 6pt;
    text-align: left;
    vertical-align: top;
}

th {
    background: #eef0f3;
    font-weight: 600;
}

a {
    color: #1a4f8b;
    text-decoration: none;
}

em { font-style: italic; }
strong { font-weight: 700; }

/* TOC styling */
.toc {
    page-break-after: always;
}
.toc h1 {
    page-break-before: auto;
}
.toc ul {
    list-style: none;
    margin-left: 0;
}
.toc > ul > li {
    margin: 0.3em 0;
    font-size: 11pt;
}
.toc > ul > li > ul > li {
    margin-left: 1.2em;
    font-size: 10pt;
    color: #444;
}

/* Title page */
.title-page {
    page-break-after: always;
    text-align: center;
    padding-top: 30vh;
}
.title-page .title {
    font-family: "Helvetica Neue", Arial, sans-serif;
    font-size: 32pt;
    font-weight: 700;
    margin-bottom: 0.3em;
    border: none;
}
.title-page .subtitle {
    font-family: "Helvetica Neue", Arial, sans-serif;
    font-size: 16pt;
    font-weight: 400;
    color: #555;
    margin-bottom: 4em;
}
.title-page .author {
    font-size: 12pt;
    color: #333;
}
.title-page .meta {
    margin-top: 6em;
    font-size: 10pt;
    color: #777;
}
"""


def build_html() -> str:
    """Concatenate all markdown files and render to a single HTML string."""
    md = markdown.Markdown(
        extensions=[
            "extra",        # tables, fenced code, footnotes, etc.
            "sane_lists",
            "toc",
            "codehilite",
        ],
        extension_configs={
            "codehilite": {"guess_lang": False, "noclasses": True},
        },
    )

    body_parts: list[str] = []

    # Title page
    body_parts.append(
        '<section class="title-page">'
        '<div class="title">GGML in Practice</div>'
        '<div class="subtitle">Building Portable, High-Performance Inference Engines in C/C++</div>'
        '<div class="author">A Technical Manuscript</div>'
        '<div class="meta">~95,000 words · 20 chapters · 4 appendices</div>'
        '</section>'
    )

    # We'll render each file separately so toc state doesn't bleed across.
    rendered_files: list[tuple[str, str]] = []
    for fname in ORDER:
        path = ROOT / fname
        if not path.exists():
            print(f"WARNING: {fname} not found, skipping", file=sys.stderr)
            continue
        text = path.read_text(encoding="utf-8")
        md.reset()
        html = md.convert(text)
        rendered_files.append((fname, html))

    # Build TOC from the first heading of each file (the chapter title)
    import re
    toc_items: list[str] = []
    for fname, html in rendered_files:
        m = re.search(r"<h1[^>]*>(.*?)</h1>", html, re.DOTALL)
        if m:
            title = re.sub(r"<[^>]+>", "", m.group(1)).strip()
            toc_items.append(f"<li>{title}</li>")
    body_parts.append(
        '<section class="toc"><h1>Contents</h1><ul>'
        + "".join(toc_items)
        + "</ul></section>"
    )

    # Append all chapter HTML
    for _fname, html in rendered_files:
        body_parts.append(f'<section class="chapter">{html}</section>')

    body = "\n".join(body_parts)
    full_html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>GGML in Practice</title>
<style>{CSS}</style>
</head>
<body>
{body}
</body>
</html>
"""
    return full_html


def main() -> int:
    out_html = ROOT / "ggml_in_practice.html"
    out_pdf = ROOT / "ggml_in_practice.pdf"

    print("Building HTML...", file=sys.stderr)
    html = build_html()
    out_html.write_text(html, encoding="utf-8")
    print(f"  wrote {out_html} ({len(html):,} bytes)", file=sys.stderr)

    print("Rendering PDF via headless Chrome...", file=sys.stderr)
    cmd = [
        "google-chrome",
        "--headless=new",
        "--disable-gpu",
        "--no-sandbox",
        "--no-pdf-header-footer",
        f"--print-to-pdf={out_pdf}",
        f"file://{out_html.absolute()}",
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print("Chrome failed:", file=sys.stderr)
        print(result.stdout, file=sys.stderr)
        print(result.stderr, file=sys.stderr)
        return 1

    if not out_pdf.exists():
        print("PDF not produced", file=sys.stderr)
        return 1

    size_mb = out_pdf.stat().st_size / (1024 * 1024)
    print(f"  wrote {out_pdf} ({size_mb:.2f} MB)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
