"""Obsidian Vault initialization and attachment config helper."""

from __future__ import annotations

import json
from pathlib import Path

DEFAULT_OBSIDIAN_APP_JSON = {
    "attachmentFolderPath": "./assets",
    "newLinkFormat": "relative",
    "useMarkdownLinks": False,
    "strictLineBreaks": False,
    "readableLineLength": True,
    "showLineNumber": True,
}


def init_obsidian_vault(vault_dir: Path, domains: list[str] | None = None) -> Path:
    """Create a ready-to-open Obsidian Vault with English domain folders."""
    domains = domains or [
        "AI-Embodied-Intelligence",
        "Fitness",
        "Finance-Investing",
        "Music-Theory",
    ]
    obs_dir = vault_dir / ".obsidian"
    obs_dir.mkdir(parents=True, exist_ok=True)
    app_json = obs_dir / "app.json"
    if not app_json.exists():
        app_json.write_text(json.dumps(DEFAULT_OBSIDIAN_APP_JSON, indent=2) + "\n", encoding="utf-8")

    for d in domains:
        (vault_dir / d).mkdir(parents=True, exist_ok=True)
    return vault_dir
