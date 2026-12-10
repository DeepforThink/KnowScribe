"""Notion exporter: offline Markdown+Assets import bundle AND optional direct Notion API push."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import requests

from knowscribe.exporters.converters import (
    collect_markdown_files,
    convert_obsidian_callouts,
    convert_obsidian_embeds_to_markdown,
    convert_obsidian_wikilinks,
    copy_referenced_assets,
    parse_frontmatter,
)

NOTION_API_VERSION = "2022-06-28"


def export_to_notion_bundle(source: Path, out_dir: Path) -> dict[str, int | str]:
    """Create a Notion-ready folder (`Import -> Markdown & CSV`) with clean relative assets."""
    out_dir.mkdir(parents=True, exist_ok=True)
    md_files = collect_markdown_files(source)
    base_root = source.parent if source.is_file() else source

    notes_exported = 0
    assets_copied = 0

    for md_path in md_files:
        rel_md = md_path.relative_to(base_root)
        dest_md = out_dir / rel_md
        dest_md.parent.mkdir(parents=True, exist_ok=True)

        raw = md_path.read_text(encoding="utf-8")
        meta, body = parse_frontmatter(raw)

        # Notion imports love an assets folder next to the markdown file
        assets_root = dest_md.parent / "assets"
        copied_map = copy_referenced_assets(md_path, body, assets_root, preserve_subpath=True)
        assets_copied += len(copied_map)

        rel_map = {
            orig: os.path.relpath(dest_img, dest_md.parent).replace("\\", "/")
            for orig, dest_img in copied_map.items()
        }

        converted = convert_obsidian_embeds_to_markdown(body, rel_map, use_html_width=False)
        converted = convert_obsidian_wikilinks(converted, mode="relative_md")
        converted = convert_obsidian_callouts(converted)

        # Notion does not parse YAML frontmatter on import—render key metadata as a neat top summary strip
        header_lines: list[str] = []
        if meta:
            tags = meta.get("tags") or []
            if isinstance(tags, list) and tags:
                header_lines.append("Tags: " + " ".join(f"`#{t}`" for t in tags))
            if meta.get("source"):
                header_lines.append(f"Source: {meta['source']}")
            if meta.get("coach") or meta.get("creator"):
                header_lines.append(f"Creator: {meta.get('coach') or meta.get('creator')}")
        meta_block = ("> " + " · ".join(header_lines) + "\n\n") if header_lines else ""

        dest_md.write_text(meta_block + converted.lstrip("\n").rstrip() + "\n", encoding="utf-8")
        notes_exported += 1

    return {
        "target": "notion",
        "out_dir": str(out_dir),
        "notes_exported": notes_exported,
        "assets_copied": assets_copied,
    }


def _rich_text(text: str) -> list[dict[str, Any]]:
    """Parse inline Markdown links `[label](url)` into Notion rich_text objects."""
    parts: list[dict[str, Any]] = []
    link_re = re.compile(r"\[([^\]]+)\]\((https?://[^)]+)\)")
    pos = 0
    for m in link_re.finditer(text):
        if m.start() > pos:
            chunk = text[pos : m.start()]
            parts.append({"type": "text", "text": {"content": chunk[:1900]}})
        parts.append(
            {
                "type": "text",
                "text": {"content": m.group(1)[:1900], "link": {"url": m.group(2)}},
            }
        )
        pos = m.end()
    if pos < len(text):
        parts.append({"type": "text", "text": {"content": text[pos:][:1900]}})
    return parts or [{"type": "text", "text": {"content": ""}}]


def markdown_to_notion_blocks(markdown: str) -> list[dict[str, Any]]:
    """Convert Markdown prose (headings, bullets, blockquotes, equations, paragraphs) to Notion API blocks."""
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
            lang = line[3:].strip() or "plain text"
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
            blocks.append(
                {
                    "object": "block",
                    "type": "equation",
                    "equation": {"expression": "\n".join(eq_lines).strip()[:1000]},
                }
            )
            i += 1
            continue
        if line.startswith("# "):
            blocks.append({"object": "block", "type": "heading_1", "heading_1": {"rich_text": _rich_text(line[2:].strip())}})
        elif line.startswith("## "):
            blocks.append({"object": "block", "type": "heading_2", "heading_2": {"rich_text": _rich_text(line[3:].strip())}})
        elif line.startswith("### ") or line.startswith("#### "):
            txt = re.sub(r"^#{3,4}\s+", "", line).strip()
            blocks.append({"object": "block", "type": "heading_3", "heading_3": {"rich_text": _rich_text(txt)}})
        elif line.startswith("- ") or line.startswith("* "):
            blocks.append(
                {
                    "object": "block",
                    "type": "bulleted_list_item",
                    "bulleted_list_item": {"rich_text": _rich_text(line[2:].strip())},
                }
            )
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
    """Push a single KnowScribe Markdown note directly to Notion via REST API (chunks of 100 blocks)."""
    api_token = token or os.getenv("NOTION_TOKEN")
    parent_id = parent_page_id or os.getenv("NOTION_PARENT_PAGE_ID")
    if not api_token or not parent_id:
        raise RuntimeError("Missing NOTION_TOKEN or NOTION_PARENT_PAGE_ID. Configure them in .env or pass flags.")

    raw = md_path.read_text(encoding="utf-8")
    meta, body = parse_frontmatter(raw)
    title = str(meta.get("title") or md_path.stem.replace("_", " "))
    cleaned = convert_obsidian_wikilinks(convert_obsidian_callouts(body), mode="plain")
    blocks = markdown_to_notion_blocks(cleaned)

    headers = {
        "Authorization": f"Bearer {api_token}",
        "Content-Type": "application/json",
        "Notion-Version": NOTION_API_VERSION,
    }
    payload = {
        "parent": {"page_id": parent_id},
        "properties": {"title": {"title": [{"text": {"content": title[:200]}}]}},
        "children": blocks[:100],
    }
    resp = requests.post("https://api.notion.com/v1/pages", headers=headers, json=payload, timeout=30)
    resp.raise_for_status()
    page = resp.json()
    page_id = page["id"]

    # Append remaining blocks in batches of 100
    for start in range(100, len(blocks), 100):
        chunk = blocks[start : start + 100]
        r2 = requests.patch(
            f"https://api.notion.com/v1/blocks/{page_id}/children",
            headers=headers,
            json={"children": chunk},
            timeout=30,
        )
        r2.raise_for_status()
    return {"page_id": page_id, "url": page.get("url", ""), "blocks_pushed": len(blocks)}
