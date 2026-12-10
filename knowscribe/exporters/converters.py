"""Shared Obsidian-Markdown parsing and conversion primitives for KnowScribe exporters."""

from __future__ import annotations

import re
import shutil
from pathlib import Path
from typing import Any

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
    raw_yaml = m.group(1)
    body = markdown[m.end() :]
    try:
        meta = yaml.safe_load(raw_yaml) or {}
        if not isinstance(meta, dict):
            meta = {}
    except yaml.YAMLError:
        meta = {}
    return meta, body


def split_obsidian_target(raw: str) -> tuple[str, str | None]:
    """Parse Obsidian `target|alias` (handling escaped `\\|` inside Markdown tables)."""
    if "\\|" in raw:
        left, right = raw.split("\\|", 1)
        return left.strip(), right.strip()
    if "|" in raw:
        left, right = raw.split("|", 1)
        return left.strip(), right.strip()
    return raw.strip(), None


def copy_referenced_assets(
    source_md: Path,
    body: str,
    dest_assets_root: Path,
    *,
    preserve_subpath: bool = True,
) -> dict[str, Path]:
    """Copy every image referenced via `![[...]]` into `dest_assets_root` and return mapping."""
    copied: dict[str, Path] = {}
    for m in IMAGE_EMBED_RE.finditer(body):
        target, _ = split_obsidian_target(m.group(1))
        src_img = (source_md.parent / target).resolve()
        if not src_img.exists() or not src_img.is_file():
            continue
        if preserve_subpath:
            rel_target = Path(target)
            # Strip leading "assets/" so we don't double-nest assets/assets/
            parts = rel_target.parts
            if parts and parts[0] == "assets":
                rel_target = Path(*parts[1:]) if len(parts) > 1 else Path(src_img.name)
            dest_img = dest_assets_root / rel_target
        else:
            # Flatten with parent folder prefix to avoid filename collisions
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


def convert_obsidian_wikilinks(
    body: str,
    *,
    mode: str = "relative_md",
) -> str:
    """Convert `[[Target|Label]]` into standard Markdown links or plain text."""

    def _repl(m: re.Match[str]) -> str:
        target, alias = split_obsidian_target(m.group(1))
        clean_target = target.split("#", 1)[0].strip()
        anchor = ""
        if "#" in target:
            anchor = "#" + target.split("#", 1)[1].strip().lower().replace(" ", "-")
        label = alias or Path(clean_target).name.replace("_", " ")
        if mode == "plain":
            return label
        if mode == "relative_md":
            href = clean_target if clean_target.endswith(".md") else f"{clean_target}.md"
            return f"[{label}]({href}{anchor})"
        return m.group(0)

    return WIKILINK_RE.sub(_repl, body)


def convert_obsidian_callouts(body: str) -> str:
    """Convert Obsidian `> [!tip] Title` callouts into clean portable blockquotes."""
    icon_map = {
        "info": "ℹ️",
        "tip": "💡",
        "important": "❗",
        "warning": "⚠️",
        "caution": "🚨",
        "note": "📝",
        "question": "❓",
        "example": "🧪",
    }
    out_lines: list[str] = []
    for line in body.splitlines():
        m = CALLOUT_HEADER_RE.match(line)
        if m:
            kind = m.group(1).lower()
            title = m.group(2).strip() or kind.capitalize()
            icon = icon_map.get(kind, "📌")
            out_lines.append(f"> **{icon} {title}**")
        else:
            out_lines.append(line)
    return "\n".join(out_lines)


def collect_markdown_files(source: Path) -> list[Path]:
    """Return sorted list of `.md` files from either a single file or a directory tree."""
    if source.is_file():
        return [source]
    return sorted(p for p in source.rglob("*.md") if not any(part.startswith(".") for part in p.parts))
