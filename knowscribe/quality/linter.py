"""Whole-vault Karpathy LLM-Wiki linter (`knowscribe lint`)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from knowscribe.exporters.converters import (
    WIKILINK_RE,
    collect_markdown_files,
    parse_frontmatter,
    split_obsidian_target,
)
from knowscribe.quality.auditor import audit_note


def _normalize_heading(text: str) -> str:
    clean = re.sub(r"^\d+(?:\.\d+)*\.?\s*", "", text.strip().lower())
    clean = re.sub(r"[^a-z0-9\u4e00-\u9fff]+", " ", clean).strip()
    return clean


def lint_vault(vault_dir: Path) -> dict[str, Any]:
    """Audit an entire KnowledgeVault or series directory for structural & wiki health.

    Checks:
      - Per-note CJK headings, missing image embeds, and AI speaker/classroom slop
      - Orphan PNG files unreferenced by any note
      - Broken `[[wikilinks]]`
      - Orphan notes (content notes with 0 inbound and 0 outbound links)
      - Duplicate H2 section headings across different notes (merge candidates)
      - Missing frontmatter `title` or `tags`
    """
    root = vault_dir.resolve()
    md_files = collect_markdown_files(root)

    stems: set[str] = {p.stem for p in md_files}
    rel_no_ext: set[str] = {str(p.relative_to(root)).replace("\\", "/")[:-3] for p in md_files}
    other_files: set[str] = {
        p.name for p in root.rglob("*") if p.is_file() and not any(part.startswith(".") for part in p.parts)
    } | {
        str(p.relative_to(root)).replace("\\", "/")
        for p in root.rglob("*")
        if p.is_file() and not any(part.startswith(".") for part in p.parts)
    }

    cjk_headings: list[str] = []
    missing_embeds: list[str] = []
    slop_hits: list[str] = []
    broken_wikilinks: list[str] = []
    missing_frontmatter: list[str] = []
    used_pngs: set[Path] = set()

    outbound_count: dict[str, int] = {p.stem: 0 for p in md_files}
    inbound_count: dict[str, int] = {p.stem: 0 for p in md_files}
    h2_owners: dict[str, list[str]] = {}

    for md in md_files:
        rel = str(md.relative_to(root)).replace("\\", "/")
        raw = md.read_text(encoding="utf-8")
        meta, body = parse_frontmatter(raw)

        if not meta.get("title") or not meta.get("tags"):
            missing_frontmatter.append(rel)

        # Reuse single-note auditor (without timestamp enforcement, since slide/index notes don't require them)
        rep = audit_note(md, assets_dir=None, require_timestamp_links=False, prune_orphans=False)
        for h in rep["cjk_headings"]:
            cjk_headings.append(f"{rel} ({h})")
        for m in rep["missing_embeds"]:
            missing_embeds.append(f"{rel} -> {m}")
        if rep["slop_hits"]:
            slop_hits.append(f"{rel}: {', '.join(rep['slop_hits'])}")

        # Track referenced PNGs
        for embed_raw in re.findall(r"!\[\[([^\]]+)\]\]", body):
            target, _ = split_obsidian_target(embed_raw)
            img = (md.parent / target).resolve()
            if img.is_file():
                used_pngs.add(img)

        # Check [[wikilinks]] and link graph connectivity
        for m in WIKILINK_RE.finditer(body):
            target, _ = split_obsidian_target(m.group(1))
            clean = target.split("#", 1)[0].strip()
            if not clean:
                continue
            no_md = clean[:-3] if clean.endswith(".md") else clean
            stem_name = Path(no_md).name
            if no_md in rel_no_ext or stem_name in stems or clean in other_files:
                if stem_name in inbound_count and stem_name != md.stem:
                    outbound_count[md.stem] += 1
                    inbound_count[stem_name] += 1
            else:
                broken_wikilinks.append(f"{rel} -> [[{clean}]]")

        # Track H2 headings to surface cross-note merge candidates
        if not md.stem.startswith("00_"):
            for line in body.splitlines():
                m_h2 = re.match(r"^##\s+(.+)$", line.strip())
                if m_h2:
                    norm = _normalize_heading(m_h2.group(1))
                    if len(norm) >= 8 and norm not in {
                        "concept relationship graph",
                        "learning roadmap",
                        "node directory",
                        "source videos",
                    }:
                        h2_owners.setdefault(norm, []).append(rel)

    all_pngs = {
        p.resolve()
        for p in root.rglob("*.png")
        if not any(part.startswith(".") for part in p.parts)
    }
    orphan_pngs = sorted(str(p.relative_to(root)).replace("\\", "/") for p in (all_pngs - used_pngs))

    orphan_notes = [
        str(p.relative_to(root)).replace("\\", "/")
        for p in md_files
        if not p.stem.startswith("00_")
        and outbound_count.get(p.stem, 0) == 0
        and inbound_count.get(p.stem, 0) == 0
    ]

    duplicate_sections = [
        {"heading": h, "notes": sorted(set(owners))}
        for h, owners in sorted(h2_owners.items())
        if len(set(owners)) >= 2
    ]

    hard_errors = len(cjk_headings) + len(missing_embeds) + len(orphan_pngs) + len(broken_wikilinks)
    return {
        "passed": hard_errors == 0,
        "vault_dir": str(root),
        "notes_scanned": len(md_files),
        "pngs_scanned": len(all_pngs),
        "hard_error_count": hard_errors,
        "cjk_headings": cjk_headings,
        "missing_embeds": missing_embeds,
        "orphan_pngs": orphan_pngs,
        "broken_wikilinks": broken_wikilinks,
        "slop_hits": slop_hits,
        "orphan_notes": orphan_notes,
        "missing_frontmatter": missing_frontmatter,
        "merge_candidates": duplicate_sections,
    }
