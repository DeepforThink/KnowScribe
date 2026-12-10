"""SiYuan Note exporter: offline Markdown package and local Kernel HTTP API sync."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import requests

from knowscribe.exporters.converters import (
    convert_obsidian_callouts,
    convert_obsidian_wikilinks,
    export_markdown_tree,
    parse_frontmatter,
)


def export_to_siyuan_package(source: Path, out_dir: Path) -> dict[str, int | str]:
    """Export into a SiYuan-importable Markdown directory."""
    return export_markdown_tree(source, out_dir, target="siyuan", use_html_width=False, keep_frontmatter=False)


def push_note_to_siyuan(
    md_path: Path,
    *,
    notebook_id: str | None = None,
    doc_path: str | None = None,
    api_url: str | None = None,
    token: str | None = None,
) -> dict[str, Any]:
    """Push a Markdown note into a running local SiYuan Note instance via Kernel HTTP API."""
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
