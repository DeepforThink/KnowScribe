"""Standard CommonMark / GFM exporter (Yuque, Feishu/Lark, Typora, Joplin, Bear, GitHub)."""

from __future__ import annotations

import os
from pathlib import Path

from knowscribe.exporters.converters import (
    collect_markdown_files,
    convert_obsidian_callouts,
    convert_obsidian_embeds_to_markdown,
    convert_obsidian_wikilinks,
    copy_referenced_assets,
    parse_frontmatter,
)


def export_to_standard_markdown(
    source: Path,
    out_dir: Path,
    *,
    use_html_width: bool = False,
    strip_frontmatter: bool = False,
) -> dict[str, int | str]:
    """Export Obsidian notes into portable CommonMark/GFM compatible with Yuque, Feishu, Typora & GitHub."""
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

        assets_root = dest_md.parent / "assets"
        copied_map = copy_referenced_assets(md_path, body, assets_root, preserve_subpath=True)
        assets_copied += len(copied_map)

        rel_map = {
            orig: os.path.relpath(dest_img, dest_md.parent).replace("\\", "/")
            for orig, dest_img in copied_map.items()
        }

        converted = convert_obsidian_embeds_to_markdown(body, rel_map, use_html_width=use_html_width)
        converted = convert_obsidian_wikilinks(converted, mode="relative_md")
        converted = convert_obsidian_callouts(converted)

        if strip_frontmatter or not meta:
            final_text = converted.lstrip("\n")
        else:
            # Re-attach original frontmatter cleanly
            fm_prefix = raw[: len(raw) - len(body)]
            final_text = fm_prefix + converted

        dest_md.write_text(final_text.rstrip() + "\n", encoding="utf-8")
        notes_exported += 1

    return {
        "target": "markdown",
        "out_dir": str(out_dir),
        "notes_exported": notes_exported,
        "assets_copied": assets_copied,
    }
