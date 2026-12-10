"""SiYuan Note (思源笔记) exporter: offline Markdown package AND direct Local Kernel HTTP API sync."""

from __future__ import annotations

import os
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


def export_to_siyuan_package(source: Path, out_dir: Path) -> dict[str, int | str]:
    """Export into a SiYuan-importable Markdown directory (`导入 -> Markdown 目录`)."""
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
        _, body = parse_frontmatter(raw)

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

        dest_md.write_text(converted.lstrip("\n").rstrip() + "\n", encoding="utf-8")
        notes_exported += 1

    return {
        "target": "siyuan",
        "out_dir": str(out_dir),
        "notes_exported": notes_exported,
        "assets_copied": assets_copied,
    }


def push_note_to_siyuan(
    md_path: Path,
    *,
    notebook_id: str | None = None,
    doc_path: str | None = None,
    api_url: str | None = None,
    token: str | None = None,
) -> dict[str, Any]:
    """Push a Markdown note directly into a running local SiYuan Note instance via Kernel HTTP API."""
    url = (api_url or os.getenv("SIYUAN_API_URL", "http://127.0.0.1:6806")).rstrip("/")
    nb_id = notebook_id or os.getenv("SIYUAN_NOTEBOOK_ID")
    api_token = token or os.getenv("SIYUAN_API_TOKEN", "")
    if not nb_id:
        raise RuntimeError("Missing SIYUAN_NOTEBOOK_ID. Set it in .env or pass --siyuan-notebook.")

    raw = md_path.read_text(encoding="utf-8")
    meta, body = parse_frontmatter(raw)
    title = str(meta.get("title") or md_path.stem)
    target_path = doc_path or f"/KnowScribe/{title}"
    cleaned = convert_obsidian_wikilinks(convert_obsidian_callouts(body), mode="plain")

    headers = {"Content-Type": "application/json"}
    if api_token:
        headers["Authorization"] = f"Token {api_token}"

    resp = requests.post(
        f"{url}/api/filetree/createDocWithMd",
        headers=headers,
        json={"notebook": nb_id, "path": target_path, "markdown": cleaned},
        timeout=20,
    )
    resp.raise_for_status()
    data = resp.json()
    if data.get("code") != 0:
        raise RuntimeError(f"SiYuan API error: {data}")
    return {"doc_id": data.get("data"), "path": target_path}
