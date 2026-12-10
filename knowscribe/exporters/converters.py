"""Shared Obsidian-Markdown conversion primitives and generic tree exporter."""

from __future__ import annotations

import os
import re
import shutil
from pathlib import Path
from typing import Any, Callable

import yaml

FRONTMATTER_RE = re.compile(r"^---\n(.*?)\n---\n", re.S)
IMAGE_EMBED_RE = re.compile(r"!\[\[([^\]]+)\]\]")
WIKILINK_RE = re.compile(r"(?<!!)\[\[([^\]]+)\]\]")
CALLOUT_HEADER_RE = re.compile(r"^>\s*\[!([a-zA-Z0-9_-]+)\]\s*(.*)$")


def parse_frontmatter(markdown: str) -> tuple[dict[str, Any], str]:
    """Split optional YAML frontmatter from Markdown body."""
    m = FRONTMATTER_RE.match(markdown)
    if not m:
        return {}, markdown
    body = markdown[m.end() :]
    try:
        meta = yaml.safe_load(m.group(1)) or {}
        if not isinstance(meta, dict):
            meta = {}
    except yaml.YAMLError:
        meta = {}
    return meta, body


def split_obsidian_target(raw: str) -> tuple[str, str | None]:
    """Parse Obsidian `target|alias` (handling escaped `\\|` inside Markdown tables)."""
    sep = "\\|" if "\\|" in raw else ("|" if "|" in raw else None)
    if sep is None:
        return raw.strip(), None
    left, right = raw.split(sep, 1)
    return left.strip(), right.strip()


def copy_referenced_assets(
    source_md: Path,
    body: str,
    dest_assets_root: Path,
    *,
    preserve_subpath: bool = True,
) -> dict[str, Path]:
    """Copy every image referenced via `![[...]]` into `dest_assets_root`."""
    copied: dict[str, Path] = {}
    for m in IMAGE_EMBED_RE.finditer(body):
        target, _ = split_obsidian_target(m.group(1))
        src_img = (source_md.parent / target).resolve()
        if not src_img.is_file():
            continue
        if preserve_subpath:
            parts = Path(target).parts
            rel_target = Path(*parts[1:]) if parts and parts[0] == "assets" and len(parts) > 1 else Path(src_img.name)
            dest_img = dest_assets_root / rel_target
        else:
            dest_img = dest_assets_root / f"{src_img.parent.name}_{src_img.name}"
        dest_img.parent.mkdir(parents=True, exist_ok=True)
        if not dest_img.exists():
            shutil.copy2(src_img, dest_img)
        copied[target] = dest_img
    return copied


def convert_obsidian_embeds_to_markdown(
    body: str,
    asset_rel_map: dict[str, str],
    *,
    use_html_width: bool = False,
) -> str:
    """Replace Obsidian `![[path|width]]` embeds with standard Markdown or HTML `<img>`."""

    def _repl(m: re.Match[str]) -> str:
        target, modifier = split_obsidian_target(m.group(1))
        rel = asset_rel_map.get(target, target)
        alt = Path(target).stem.replace("_", " ")
        if use_html_width and modifier and modifier.isdigit():
            return f'<img src="{rel}" alt="{alt}" width="{modifier}" />'
        return f"![{alt}]({rel})"

    return IMAGE_EMBED_RE.sub(_repl, body)


def convert_obsidian_wikilinks(body: str, *, mode: str = "relative_md") -> str:
    """Convert `[[Target|Label]]` into standard relative Markdown links or plain text."""

    def _repl(m: re.Match[str]) -> str:
        target, alias = split_obsidian_target(m.group(1))
        clean_target = target.split("#", 1)[0].strip()
        anchor = "#" + target.split("#", 1)[1].strip().lower().replace(" ", "-") if "#" in target else ""
        label = alias or Path(clean_target).name.replace("_", " ")
        if mode == "plain":
            return label
        if mode == "relative_md":
            href = clean_target if clean_target.endswith(".md") else f"{clean_target}.md"
            return f"[{label}]({href}{anchor})"
        return m.group(0)

    return WIKILINK_RE.sub(_repl, body)


def convert_obsidian_callouts(body: str) -> str:
    """Convert Obsidian `> [!tip] Title` callouts into portable blockquotes."""
    out_lines: list[str] = []
    for line in body.splitlines():
        m = CALLOUT_HEADER_RE.match(line)
        if m:
            title = m.group(2).strip() or m.group(1).capitalize()
            out_lines.append(f"> **{title}**")
        else:
            out_lines.append(line)
    return "\n".join(out_lines)


def collect_markdown_files(source: Path) -> list[Path]:
    """Return sorted `.md` files from a single file or directory tree."""
    if source.is_file():
        return [source]
    return sorted(p for p in source.rglob("*.md") if not any(part.startswith(".") for part in p.parts))


def export_markdown_tree(
    source: Path,
    out_dir: Path,
    *,
    target: str,
    use_html_width: bool = False,
    keep_frontmatter: bool = True,
    header_builder: Callable[[dict[str, Any]], str] | None = None,
) -> dict[str, int | str]:
    """Export Obsidian notes and referenced assets into a portable Markdown folder."""
    out_dir.mkdir(parents=True, exist_ok=True)
    md_files = collect_markdown_files(source)
    base_root = source.parent if source.is_file() else source

    notes_exported = 0
    assets_copied = 0

    for md_path in md_files:
        dest_md = out_dir / md_path.relative_to(base_root)
        dest_md.parent.mkdir(parents=True, exist_ok=True)

        raw = md_path.read_text(encoding="utf-8")
        meta, body = parse_frontmatter(raw)

        copied_map = copy_referenced_assets(md_path, body, dest_md.parent / "assets", preserve_subpath=True)
        assets_copied += len(copied_map)
        rel_map = {
            orig: os.path.relpath(dest_img, dest_md.parent).replace("\\", "/")
            for orig, dest_img in copied_map.items()
        }

        converted = convert_obsidian_embeds_to_markdown(body, rel_map, use_html_width=use_html_width)
        converted = convert_obsidian_wikilinks(converted, mode="relative_md")
        converted = convert_obsidian_callouts(converted)

        if header_builder is not None:
            prefix = header_builder(meta)
            final_text = prefix + converted.lstrip("\n")
        elif keep_frontmatter and meta:
            final_text = raw[: len(raw) - len(body)] + converted
        else:
            final_text = converted.lstrip("\n")

        dest_md.write_text(final_text.rstrip() + "\n", encoding="utf-8")
        notes_exported += 1

    return {
        "target": target,
        "out_dir": str(out_dir),
        "notes_exported": notes_exported,
        "assets_copied": assets_copied,
    }
