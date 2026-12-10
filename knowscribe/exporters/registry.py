"""Exporter registry routing Obsidian notes to supported PKM and study apps."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from knowscribe.exporters.anki import export_to_anki_tsv
from knowscribe.exporters.converters import export_markdown_tree
from knowscribe.exporters.graph import export_to_knowledge_graph
from knowscribe.exporters.logseq import export_to_logseq
from knowscribe.exporters.mindmap import export_to_mindmap
from knowscribe.exporters.notion import export_to_notion_bundle
from knowscribe.exporters.siyuan import export_to_siyuan_package

SUPPORTED_TARGETS = ("markdown", "notion", "logseq", "siyuan", "anki", "mindmap", "graph")


def export_vault(source: Path, target: str, out_dir: Path) -> dict[str, Any]:
    """Export a KnowScribe Markdown note or folder to one or all supported formats."""
    t = target.lower().strip()
    if t == "all":
        return {"target": "all", "results": {name: export_vault(source, name, out_dir / name) for name in SUPPORTED_TARGETS}}
    if t in ("markdown", "github", "yuque", "feishu", "typora", "joplin"):
        return export_markdown_tree(source, out_dir, target="markdown", use_html_width=(t == "github"))
    if t == "notion":
        return export_to_notion_bundle(source, out_dir)
    if t == "logseq":
        return export_to_logseq(source, out_dir)
    if t == "siyuan":
        return export_to_siyuan_package(source, out_dir)
    if t == "anki":
        return export_to_anki_tsv(source, out_dir)
    if t in ("mindmap", "xmind", "markmap"):
        return export_to_mindmap(source, out_dir)
    if t in ("graph", "canvas"):
        return export_to_knowledge_graph(source, out_dir, write_html=True)
    raise ValueError(f"Unsupported export target: {target!r}. Choose from: {', '.join(SUPPORTED_TARGETS)}, all")
