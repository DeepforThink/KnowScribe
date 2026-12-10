"""Notion exporter: offline Markdown+Assets import bundle and direct Notion REST API sync."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import requests

from knowscribe.exporters.converters import (
    convert_obsidian_callouts,
    convert_obsidian_wikilinks,
    export_markdown_tree,
    parse_frontmatter,
)

NOTION_API_VERSION = "2022-06-28"
LINK_RE = re.compile(r"\[([^\]]+)\]\((https?://[^)]+)\)")


def _notion_header(meta: dict[str, Any]) -> str:
    if not meta:
        return ""
    parts: list[str] = []
    tags = meta.get("tags") or []
    if isinstance(tags, list) and tags:
        parts.append("Tags: " + " ".join(f"`#{t}`" for t in tags))
    if meta.get("source"):
        parts.append(f"Source: {meta['source']}")
    if meta.get("coach") or meta.get("creator"):
        parts.append(f"Creator: {meta.get('coach') or meta.get('creator')}")
    return ("> " + " · ".join(parts) + "\n\n") if parts else ""


def export_to_notion_bundle(source: Path, out_dir: Path) -> dict[str, int | str]:
    """Create a Notion-ready folder (`Import -> Markdown & CSV`) with relative assets."""
    return export_markdown_tree(
        source,
        out_dir,
        target="notion",
        use_html_width=False,
        keep_frontmatter=False,
        header_builder=_notion_header,
    )


def _rich_text(text: str) -> list[dict[str, Any]]:
    parts: list[dict[str, Any]] = []
    pos = 0
    for m in LINK_RE.finditer(text):
        if m.start() > pos:
            parts.append({"type": "text", "text": {"content": text[pos : m.start()][:1900]}})
        parts.append({"type": "text", "text": {"content": m.group(1)[:1900], "link": {"url": m.group(2)}}})
        pos = m.end()
    if pos < len(text):
        parts.append({"type": "text", "text": {"content": text[pos:][:1900]}})
    return parts or [{"type": "text", "text": {"content": ""}}]


def markdown_to_notion_blocks(markdown: str) -> list[dict[str, Any]]:
    """Convert Markdown prose (headings, bullets, quotes, equations, code) to Notion API blocks."""
    _, body = parse_frontmatter(markdown)
    blocks: list[dict[str, Any]] = []
    lines = body.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i].rstrip()
        if not line.strip():
            i += 1
            continue
        if line.startswith("```"):
            lang = line[3:].strip()
            code_lines: list[str] = []
            i += 1
            while i < len(lines) and not lines[i].startswith("```"):
                code_lines.append(lines[i])
                i += 1
            blocks.append(
                {
                    "object": "block",
                    "type": "code",
                    "code": {
                        "rich_text": [{"type": "text", "text": {"content": "\n".join(code_lines)[:1900]}}],
                        "language": "mermaid" if lang == "mermaid" else "plain text",
                    },
                }
            )
            i += 1
            continue
        if line.strip() == "$$":
            eq_lines: list[str] = []
            i += 1
            while i < len(lines) and lines[i].strip() != "$$":
                eq_lines.append(lines[i])
                i += 1
            blocks.append({"object": "block", "type": "equation", "equation": {"expression": "\n".join(eq_lines).strip()[:1000]}})
            i += 1
            continue
        if line.startswith("# "):
            blocks.append({"object": "block", "type": "heading_1", "heading_1": {"rich_text": _rich_text(line[2:].strip())}})
        elif line.startswith("## "):
            blocks.append({"object": "block", "type": "heading_2", "heading_2": {"rich_text": _rich_text(line[3:].strip())}})
        elif line.startswith(("### ", "#### ")):
            txt = re.sub(r"^#{3,4}\s+", "", line).strip()
            blocks.append({"object": "block", "type": "heading_3", "heading_3": {"rich_text": _rich_text(txt)}})
        elif line.startswith(("- ", "* ")):
            blocks.append({"object": "block", "type": "bulleted_list_item", "bulleted_list_item": {"rich_text": _rich_text(line[2:].strip())}})
        elif line.startswith("> "):
            blocks.append({"object": "block", "type": "quote", "quote": {"rich_text": _rich_text(line[2:].strip())}})
        elif line.strip() == "---":
            blocks.append({"object": "block", "type": "divider", "divider": {}})
        else:
            blocks.append({"object": "block", "type": "paragraph", "paragraph": {"rich_text": _rich_text(line.strip())}})
        i += 1
    return blocks


def push_note_to_notion(
    md_path: Path,
    *,
    token: str | None = None,
    parent_page_id: str | None = None,
) -> dict[str, Any]:
    """Push a Markdown note directly to Notion via REST API (in 100-block batches)."""
    api_token = token or os.getenv("NOTION_TOKEN")
    parent_id = parent_page_id or os.getenv("NOTION_PARENT_PAGE_ID")
    if not api_token or not parent_id:
        raise RuntimeError("Missing NOTION_TOKEN or NOTION_PARENT_PAGE_ID.")

    raw = md_path.read_text(encoding="utf-8")
    meta, body = parse_frontmatter(raw)
    title = str(meta.get("title") or md_path.stem.replace("_", " "))
    blocks = markdown_to_notion_blocks(convert_obsidian_wikilinks(convert_obsidian_callouts(body), mode="plain"))

    headers = {
        "Authorization": f"Bearer {api_token}",
        "Content-Type": "application/json",
        "Notion-Version": NOTION_API_VERSION,
    }
    resp = requests.post(
        "https://api.notion.com/v1/pages",
        headers=headers,
        json={
            "parent": {"page_id": parent_id},
            "properties": {"title": {"title": [{"text": {"content": title[:200]}}]}},
            "children": blocks[:100],
        },
        timeout=30,
    )
    resp.raise_for_status()
    page = resp.json()
    page_id = page["id"]

    for start in range(100, len(blocks), 100):
        r2 = requests.patch(
            f"https://api.notion.com/v1/blocks/{page_id}/children",
            headers=headers,
            json={"children": blocks[start : start + 100]},
            timeout=30,
        )
        r2.raise_for_status()
    return {"page_id": page_id, "url": page.get("url", ""), "blocks_pushed": len(blocks)}
