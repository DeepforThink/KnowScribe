"""Cross-note Topic-Mastery Merger (`knowscribe merge`) — Karpathy LLM-Wiki compiler."""

from __future__ import annotations

import os
import re
import shutil
from datetime import date
from pathlib import Path
from typing import Any

from openai import OpenAI

from knowscribe.diagnostics import format_actionable_error
from knowscribe.exporters.converters import IMAGE_EMBED_RE, collect_markdown_files, parse_frontmatter, split_obsidian_target
from knowscribe.pipeline import generate_concept_graph_section, normalize_obsidian_latex
from knowscribe.quality.auditor import audit_note
from knowscribe.synthesis.note_writer import HUMAN_FLOW_STYLE_GUIDE, append_wiki_log, load_profile
from knowscribe.utils import load_dotenv_file


def _relocate_note_assets(note_path: Path, body: str, out_dir: Path, slug_prefix: str) -> tuple[str, list[str]]:
    """Copy referenced images into `out_dir/assets/<slug_prefix>/` and rewrite embed paths cleanly."""
    assets_sub = out_dir / "assets" / slug_prefix
    copied: list[str] = []

    def _repl(match: re.Match[str]) -> str:
        raw_inner = match.group(1)
        target, alias = split_obsidian_target(raw_inner)
        src_img = (note_path.parent / target).resolve()
        if not src_img.is_file():
            return match.group(0)
        assets_sub.mkdir(parents=True, exist_ok=True)
        dest_name = f"{note_path.stem.lower()}_{src_img.name}"
        dest_img = assets_sub / dest_name
        if not dest_img.exists():
            shutil.copy2(src_img, dest_img)
        rel_embed = f"assets/{slug_prefix}/{dest_name}"
        copied.append(rel_embed)
        if alias:
            return f"![[{rel_embed}\\|{alias}]]"
        return f"![[{rel_embed}]]"

    rewritten = IMAGE_EMBED_RE.sub(_repl, body)
    return rewritten, copied


def merge_notes_by_topic(
    sources: list[Path],
    *,
    out_md: Path,
    topic_title: str | None = None,
    profile_path: Path | None = None,
    into_existing: bool = False,
    include_concept_graph: bool = True,
    llm_client: OpenAI | None = None,
    llm_model: str | None = None,
) -> dict[str, Any]:
    """Deduplicate and compile multiple related notes into one unified Topic-Mastery Handbook.

    Preserves verified visuals and clickable `[▶ MM:SS]` jump links, and highlights
    cross-source differences or complementary caveats with `> [!note] Cross-Source Comparison`.
    """
    load_dotenv_file()
    note_paths: list[Path] = []
    for src in sources:
        if src.is_dir():
            note_paths.extend(p for p in collect_markdown_files(src) if not p.stem.startswith("00_"))
        elif src.is_file():
            note_paths.append(src)

    if into_existing and out_md.is_file() and out_md.resolve() not in {p.resolve() for p in note_paths}:
        note_paths.insert(0, out_md)

    if len(note_paths) < 2:
        raise ValueError("Provide at least 2 Markdown notes (or a folder with >= 2 notes) to merge.")

    api_key = os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("LLM_BASE_URL", "https://api.deepseek.com/v1")
    model = llm_model or os.getenv("LLM_MODEL", "deepseek-chat")
    if llm_client is None:
        if not api_key:
            raise RuntimeError(format_actionable_error("Missing LLM_API_KEY."))
        llm_client = OpenAI(api_key=api_key, base_url=base_url)

    out_md.parent.mkdir(parents=True, exist_ok=True)
    slug_prefix = out_md.stem.lower()
    profile = load_profile(profile_path) if profile_path and profile_path.is_file() else None

    source_blocks: list[str] = []
    merged_tags: set[str] = {"knowscribe", "merged-handbook"}
    source_links: list[str] = []
    all_copied_assets: list[str] = []

    for idx, np in enumerate(note_paths, 1):
        meta, body = parse_frontmatter(np.read_text(encoding="utf-8"))
        title = str(meta.get("title") or np.stem)
        for t in meta.get("tags") or []:
            if str(t).strip():
                merged_tags.add(str(t).strip().lower())
        if meta.get("source"):
            source_links.append(str(meta["source"]))

        rewritten_body, copied = _relocate_note_assets(np, body, out_md.parent, slug_prefix)
        all_copied_assets.extend(copied)
        source_blocks.append(f"=== SOURCE {idx}: {title} ({np.name}) ===\n{rewritten_body[:14000]}")

    final_title = topic_title or out_md.stem.replace("_", " ").strip()
    profile_hint = f"Domain profile: {profile['name']}\nRules: {profile.get('writing_rules', {})}" if profile else ""

    merge_prompt = f"""Compile the {len(note_paths)} study notes below into ONE unified, deduplicated Topic-Mastery Handbook titled `{final_title}`.

{HUMAN_FLOW_STYLE_GUIDE}
{profile_hint}

STRICT MERGE COMPILER RULES:
1. Eliminate repetition: fuse overlapping explanations of the same mechanism/concept into a single authoritative section.
2. Preserve 100% of concrete technical details, exact numbers, formulas (`$...$` / `$$...$$`), and high-value visual tables (`![[assets/...]]`) together with their exact `[▶ MM:SS](...)` jump links — NEVER alter image paths or URLs.
3. Whenever two sources disagree, emphasize different edge cases, or give complementary cues, add a concise `> [!note] Cross-Source Comparison` callout explaining BOTH perspectives and when each applies (without repetitive speaker-attribution slop).
4. All Markdown headings (`#`–`####`) MUST be 100% clean English; prose in crisp natural Chinese with inline English terminology.
5. Output Markdown body starting directly with `# {final_title}` (do NOT output YAML frontmatter or wrapping code fences).

{chr(10).join(source_blocks)}
"""
    resp = llm_client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": merge_prompt}],
        temperature=0.25,
    )
    body_md = normalize_obsidian_latex((resp.choices[0].message.content or "").strip())
    if body_md.startswith("```"):
        body_md = re.sub(r"^```(?:markdown|md)?\s*\n|\n```\s*$", "", body_md).strip()

    if include_concept_graph:
        try:
            g_sec = generate_concept_graph_section(body_md, client=llm_client, model=model)
            if g_sec:
                body_md = body_md + "\n\n" + g_sec
        except Exception:
            pass

    tags_yaml = "\n".join(f"  - {t}" for t in sorted(merged_tags)[:12])
    frontmatter = (
        f"---\n"
        f"title: \"{final_title}\"\n"
        f"mode: \"wiki-merge\"\n"
        f"merged_from: {len(note_paths)}\n"
        f"created: \"{date.today().isoformat()}\"\n"
        f"tags:\n{tags_yaml}\n"
        f"---\n\n"
    )
    out_md.write_text(frontmatter + body_md + "\n", encoding="utf-8")

    assets_dir = out_md.parent / "assets" / slug_prefix
    audit_report = audit_note(
        out_md,
        assets_dir=assets_dir if assets_dir.exists() else None,
        require_timestamp_links=False,
        prune_orphans=True,
    )
    append_wiki_log(
        out_md.parent / "wiki_log.md",
        note_name=out_md.name,
        title=final_title,
        mode="wiki-merge",
        motivation=f"Merged {len(note_paths)} notes into unified handbook",
    )

    return {
        "note": str(out_md),
        "merged_sources": [str(p) for p in note_paths],
        "assets_relocated": len(all_copied_assets),
        "audit": audit_report,
    }
