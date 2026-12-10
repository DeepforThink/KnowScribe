"""Anki spaced-repetition flashcard exporter (TSV deck with MathJax & clickable video timestamps)."""

from __future__ import annotations

import re
from pathlib import Path

from knowscribe.exporters.converters import (
    collect_markdown_files,
    convert_obsidian_wikilinks,
    parse_frontmatter,
)


def _inline_math_to_anki(text: str) -> str:
    """Convert `$...$` inline LaTeX into Anki MathJax `\\(...\\)` while leaving `\\$` intact."""
    return re.sub(r"(?<!\\)\$([^$\n]+?)(?<!\\)\$", r"\\(\1\\)", text)


def _clean_cell(text: str) -> str:
    text = convert_obsidian_wikilinks(text, mode="plain")
    text = _inline_math_to_anki(text)
    text = re.sub(r"\s+", " ", text).strip()
    return text.replace("\t", " ")


def extract_flashcards_from_note(md_path: Path) -> list[tuple[str, str, str]]:
    """Extract high-signal Q&A, Wrong-vs-Right diagnostics, and subsection concept cards."""
    raw = md_path.read_text(encoding="utf-8")
    meta, body = parse_frontmatter(raw)
    note_title = str(meta.get("title") or md_path.stem.replace("_", " "))
    tags = meta.get("tags") or []
    base_tags = " ".join(
        ["knowscribe", md_path.parent.name.replace("-", "_").lower()]
        + [str(t).replace(" ", "_") for t in (tags if isinstance(tags, list) else [])]
    )

    cards: list[tuple[str, str, str]] = []
    lines = body.splitlines()
    current_h2 = ""
    current_h3 = ""
    buffer: list[str] = []

    def _flush_section() -> None:
        if not current_h3 and not current_h2:
            return
        meaningful = [
            ln.strip()
            for ln in buffer
            if ln.strip()
            and not ln.strip().startswith("|")
            and not ln.strip().startswith("![[")
            and not ln.strip().startswith("```")
            and not ln.strip().startswith("---")
        ]
        if not meaningful:
            return
        # Skip index/roadmap/source metadata headings
        heading_label = current_h3 or current_h2
        if any(k in heading_label.lower() for k in ("source video", "learning roadmap", "index", "curriculum")):
            return
        front = _clean_cell(f"[{note_title}] {heading_label}")
        back = _clean_cell("<br/>".join(meaningful[:4]))
        if len(back) >= 24:
            cards.append((front, back, base_tags))

    for ln in lines:
        m2 = re.match(r"^##\s+(.+)$", ln)
        m3 = re.match(r"^###\s+(.+)$", ln)
        if m2:
            _flush_section()
            current_h2 = m2.group(1).strip()
            current_h3 = ""
            buffer = []
            continue
        if m3:
            _flush_section()
            current_h3 = m3.group(1).strip()
            buffer = []
            continue
        # Also extract explicit Wrong vs Right table rows as dedicated diagnostic cards
        if "❌" in ln and "✅" in ln and ln.strip().startswith("|"):
            cells = [c.strip() for c in ln.strip().strip("|").split("|")]
            if len(cells) >= 2 and "![[" not in ln:
                front = _clean_cell(f"[{note_title}] Diagnostic: {cells[0]}")
                back = _clean_cell(f"Correction: {cells[1]}")
                cards.append((front, back, base_tags + " wrong_vs_right"))
        buffer.append(ln)

    _flush_section()
    return cards


def export_to_anki_tsv(source: Path, out_dir: Path) -> dict[str, int | str]:
    """Export a KnowScribe note or folder into an Anki-importable UTF-8 TSV deck (`Front\\tBack\\tTags`)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    md_files = collect_markdown_files(source)
    all_cards: list[tuple[str, str, str]] = []
    for md in md_files:
        all_cards.extend(extract_flashcards_from_note(md))

    deck_name = (source.stem if source.is_file() else source.name) + "_anki_deck.tsv"
    out_file = out_dir / deck_name
    lines = [
        "#separator:tab",
        "#html:true",
        "#tags column:3",
    ]
    for front, back, tags in all_cards:
        lines.append(f"{front}\t{back}\t{tags}")
    out_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

    return {
        "target": "anki",
        "out_dir": str(out_dir),
        "deck_file": str(out_file),
        "notes_scanned": len(md_files),
        "cards_generated": len(all_cards),
    }
