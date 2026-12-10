"""Logseq graph exporter (outliner blocks, `key:: value` properties, `pages/` + `assets/`)."""

from __future__ import annotations

import re
from pathlib import Path

from knowscribe.exporters.converters import (
    collect_markdown_files,
    convert_obsidian_callouts,
    convert_obsidian_embeds_to_markdown,
    copy_referenced_assets,
    parse_frontmatter,
)


def _format_logseq_properties(meta: dict) -> list[str]:
    props: list[str] = []
    for k, v in meta.items():
        if v is None:
            continue
        if isinstance(v, list):
            val = ", ".join(f"[[{item}]]" if k == "tags" else str(item) for item in v)
        else:
            val = str(v)
        props.append(f"{k}:: {val}")
    return props


def _to_outliner_blocks(body: str) -> str:
    """Convert standard Markdown sections into clean Logseq indented bullet blocks."""
    out: list[str] = []
    lines = body.splitlines()
    in_code = False
    current_indent = 0
    i = 0

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        if stripped.startswith("```"):
            if not in_code:
                prefix = "\t" * current_indent + "- "
                out.append(prefix + stripped)
                in_code = True
            else:
                out.append("\t" * current_indent + "  " + stripped)
                in_code = False
            i += 1
            continue

        if in_code:
            out.append("\t" * current_indent + "  " + line)
            i += 1
            continue

        if not stripped:
            i += 1
            continue

        h_match = re.match(r"^(#{1,4})\s+(.*)$", stripped)
        if h_match:
            level = len(h_match.group(1))
            if level == 1:
                current_indent = 0
                out.append(f"- # {h_match.group(2)}")
                current_indent = 1
            elif level == 2:
                out.append(f"- ## {h_match.group(2)}")
                current_indent = 1
            elif level == 3:
                out.append(f"\t- ### {h_match.group(2)}")
                current_indent = 2
            else:
                out.append(f"\t\t- #### {h_match.group(2)}")
                current_indent = 3
            i += 1
            continue

        # Keep Markdown tables grouped inside one single outliner block
        if stripped.startswith("|"):
            tbl_lines = [stripped]
            i += 1
            while i < len(lines) and lines[i].strip().startswith("|"):
                tbl_lines.append(lines[i].strip())
                i += 1
            indent = "\t" * current_indent
            out.append(f"{indent}- {tbl_lines[0]}")
            for tl in tbl_lines[1:]:
                out.append(f"{indent}  {tl}")
            continue

        if stripped.startswith("- ") or stripped.startswith("* "):
            out.append("\t" * current_indent + stripped)
        else:
            out.append("\t" * current_indent + f"- {stripped}")
        i += 1

    return "\n".join(out)


def export_to_logseq(source: Path, out_dir: Path) -> dict[str, int | str]:
    """Export Obsidian notes into a ready-to-open Logseq graph (`pages/` + `assets/`)."""
    pages_dir = out_dir / "pages"
    assets_dir = out_dir / "assets"
    pages_dir.mkdir(parents=True, exist_ok=True)
    assets_dir.mkdir(parents=True, exist_ok=True)

    md_files = collect_markdown_files(source)
    notes_exported = 0
    assets_copied = 0

    for md_path in md_files:
        raw = md_path.read_text(encoding="utf-8")
        meta, body = parse_frontmatter(raw)

        copied_map = copy_referenced_assets(md_path, body, assets_dir, preserve_subpath=False)
        assets_copied += len(copied_map)

        rel_map = {orig: f"../assets/{dest_img.name}" for orig, dest_img in copied_map.items()}
        converted = convert_obsidian_embeds_to_markdown(body, rel_map, use_html_width=False)
        converted = convert_obsidian_callouts(converted)
        # Keep Logseq-compatible `[[Page]]` links (strip alias pipe to clean `[alias]([[Page]])`)
        converted = re.sub(
            r"(?<!!)\[\[([^\]|]+)\\?\|([^\]]+)\]\]",
            lambda m: f"[{m.group(2).strip()}]([[{Path(m.group(1).strip()).name}]])",
            converted,
        )

        prop_lines = _format_logseq_properties(meta)
        outliner_body = _to_outliner_blocks(converted)
        final_text = ("\n".join(prop_lines) + "\n\n" if prop_lines else "") + outliner_body + "\n"

        page_name = md_path.stem.replace(" ", "_") + ".md"
        (pages_dir / page_name).write_text(final_text, encoding="utf-8")
        notes_exported += 1

    return {
        "target": "logseq",
        "out_dir": str(out_dir),
        "notes_exported": notes_exported,
        "assets_copied": assets_copied,
    }
