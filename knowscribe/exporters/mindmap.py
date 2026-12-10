"""Mind-Map exporter: XMind/Markmap-importable Markdown outline + interactive HTML viewer."""

from __future__ import annotations

import html
import re
from pathlib import Path

from knowscribe.exporters.converters import (
    collect_markdown_files,
    convert_obsidian_wikilinks,
    parse_frontmatter,
)

MARKMAP_HTML_TEMPLATE = """<!doctype html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{title} — KnowScribe Mind Map</title>
  <style>
    html, body {{ margin: 0; padding: 0; width: 100%; height: 100%; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }}
    .markmap {{ width: 100vw; height: 100vh; }}
    .markmap > svg {{ width: 100%; height: 100%; }}
  </style>
</head>
<body>
  <div class="markmap">
    <script type="text/template">
{markdown}
    </script>
  </div>
  <script src="https://cdn.jsdelivr.net/npm/markmap-autoloader@0.18"></script>
</body>
</html>
"""


def build_mindmap_markdown(source: Path) -> tuple[str, str]:
    """Build a clean hierarchical Markdown outline suitable for XMind / Markmap import."""
    md_files = collect_markdown_files(source)
    root_title = (source.stem if source.is_file() else source.name).replace("-", " ").replace("_", " ")
    lines: list[str] = [f"# {root_title}"]

    for md in md_files:
        raw = md.read_text(encoding="utf-8")
        meta, body = parse_frontmatter(raw)
        note_title = str(meta.get("title") or md.stem.replace("_", " "))
        lines.append(f"## {note_title}")

        for ln in body.splitlines():
            m2 = re.match(r"^##\s+(.+)$", ln)
            m3 = re.match(r"^###\s+(.+)$", ln)
            if m2:
                lines.append(f"### {m2.group(1).strip()}")
            elif m3:
                lines.append(f"#### {m3.group(1).strip()}")
            elif ln.strip().startswith("- **"):
                clean = convert_obsidian_wikilinks(ln.strip(), mode="plain")
                # Keep crisp mind-map leaf node (first sentence / up to 90 chars)
                short = clean.split("：", 1)[0] if "：" in clean and len(clean) > 95 else clean[:95]
                lines.append(short)

    return root_title, "\n".join(lines) + "\n"


def export_to_mindmap(source: Path, out_dir: Path) -> dict[str, int | str]:
    """Export a KnowScribe note or folder to both XMind/Markmap `.md` and interactive `.html`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    title, outline_md = build_mindmap_markdown(source)
    stem = (source.stem if source.is_file() else source.name) + "_mindmap"
    md_out = out_dir / f"{stem}.md"
    html_out = out_dir / f"{stem}.html"

    md_out.write_text(outline_md, encoding="utf-8")
    html_out.write_text(
        MARKMAP_HTML_TEMPLATE.format(title=html.escape(title), markdown=outline_md.replace("</script>", "<\\/script>")),
        encoding="utf-8",
    )
    return {
        "target": "mindmap",
        "out_dir": str(out_dir),
        "markdown_file": str(md_out),
        "html_file": str(html_out),
    }
