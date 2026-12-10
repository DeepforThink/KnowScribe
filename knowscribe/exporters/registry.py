"""Unified Multi-App Exporter Registry for KnowScribe."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from knowscribe.exporters.anki import export_to_anki_tsv
from knowscribe.exporters.logseq import export_to_logseq
from knowscribe.exporters.markdown_standard import export_to_standard_markdown
from knowscribe.exporters.mindmap import export_to_mindmap
from knowscribe.exporters.notion import export_to_notion_bundle
from knowscribe.exporters.siyuan import export_to_siyuan_package

SUPPORTED_TARGETS = ("markdown", "notion", "logseq", "siyuan", "anki", "mindmap")


def export_vault(source: Path, target: str, out_dir: Path) -> dict[str, Any]:
    """Export a KnowScribe Obsidian note or folder to one or all supported knowledge apps."""
    t = target.lower().strip()
    if t == "all":
        summary: dict[str, Any] = {"target": "all", "results": {}}
        for name in SUPPORTED_TARGETS:
            summary["results"][name] = export_vault(source, name, out_dir / name)
        return summary

    if t in ("markdown", "github", "yuque", "feishu", "typora", "joplin"):
        return export_to_standard_markdown(source, out_dir, use_html_width=(t == "github"))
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

    raise ValueError(f"Unsupported export target: {target!r}. Choose from: {', '.join(SUPPORTED_TARGETS)}, all")
