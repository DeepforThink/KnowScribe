"""Automated quality auditor for generated KnowScribe study notes."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from knowscribe.exporters.converters import IMAGE_EMBED_RE, parse_frontmatter, split_obsidian_target

SLOP_PATTERNS = (
    "本视频介绍了",
    "本期视频介绍了",
    "视频中",
    "视频提到",
    "视频给出",
    "视频用",
    "UP主认为",
    "UP主说",
    "UP主强调",
    "作者指出",
    "博主强调",
    "博主说",
    "课上举了",
    "在课上",
    "课堂上",
    "课上有同学",
    "有同学追问",
    "很多同学看到",
    "老师强调",
    "老师说",
    "讲师指出",
    "教授强调",
    "特意说明",
    "特意强调",
    "综上所述",
    "总而言之",
)

TIMESTAMP_LINK_RE = re.compile(
    r"\[▶[^\]]*\]\(https?://(?:www\.bilibili\.com/video/BV[0-9A-Za-z]+/\?t=\d+|(?:www\.)?youtu(?:\.be|be\.com)/[^\s)]+[?&]t=\d+)\)"
)


def audit_note(
    note_path: Path,
    *,
    assets_dir: Path | None = None,
    require_timestamp_links: bool = True,
    prune_orphans: bool = False,
    extra_slop_names: list[str] | None = None,
) -> dict[str, Any]:
    """Audit a Markdown note for CJK headings, missing/orphan images, jump links, and AI slop."""
    raw = note_path.read_text(encoding="utf-8")
    _, body = parse_frontmatter(raw)

    cjk_headings: list[str] = []
    for lineno, line in enumerate(body.splitlines(), 1):
        if re.match(r"^#{1,6}\s+", line) and re.search(r"[\u4e00-\u9fff]", line):
            cjk_headings.append(f"L{lineno}: {line}")

    embeds: list[str] = []
    missing_embeds: list[str] = []
    used_pngs: set[Path] = set()
    for m in IMAGE_EMBED_RE.finditer(body):
        target, _ = split_obsidian_target(m.group(1))
        embeds.append(target)
        img_path = (note_path.parent / target).resolve()
        if img_path.is_file():
            used_pngs.add(img_path)
        else:
            missing_embeds.append(target)

    orphan_pngs: list[str] = []
    pruned: list[str] = []
    if assets_dir and assets_dir.exists():
        for p in sorted(assets_dir.rglob("*.png")):
            if p.resolve() not in used_pngs:
                if prune_orphans:
                    p.unlink()
                    pruned.append(p.name)
                else:
                    orphan_pngs.append(p.name)

    tlinks = TIMESTAMP_LINK_RE.findall(body)
    missing_tlinks = max(0, len(embeds) - len(tlinks)) if (require_timestamp_links and embeds) else 0

    slop_hits: list[str] = []
    patterns = list(SLOP_PATTERNS)
    for name in extra_slop_names or []:
        if name:
            patterns.extend([f"{name}说", f"{name}强调", f"{name}给出", f"{name}认为", f"{name}指出"])
    for sp in patterns:
        if sp in body:
            slop_hits.append(sp)

    passed = not (cjk_headings or missing_embeds or orphan_pngs or missing_tlinks or slop_hits)
    return {
        "passed": passed,
        "note": str(note_path),
        "embed_count": len(embeds),
        "timestamp_link_count": len(tlinks),
        "cjk_headings": cjk_headings,
        "missing_embeds": missing_embeds,
        "orphan_pngs": orphan_pngs,
        "pruned_orphans": pruned,
        "missing_timestamp_links": missing_tlinks,
        "slop_hits": slop_hits,
    }
