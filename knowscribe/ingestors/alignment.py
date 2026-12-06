"""
Slide-to-Video & Term Alignment Checker
---------------------------------------
Prevents a classic, silent failure mode when building course notes:
pairing a newer semester's slides (e.g., CS 285 Spring 2026 with Flow Matching & pi0)
with an older semester's video playlist (e.g., Fall 2023) because a course webpage
left an outdated link.

Checks two dimensions before synthesis:
  1. Term / Year Consistency (e.g., "Spring 2026" vs "Fall 2023")
  2. Content Keyword Overlap between slide text and video title + transcript
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

TERM_RE = re.compile(r"\b(spring|fall|winter|summer)\s*(20\d{2})\b|\b(sp|fa|wi|su)(2\d)\b", re.I)
STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "from", "are", "was", "were", "have",
    "has", "had", "not", "but", "can", "will", "you", "your", "our", "they", "their",
    "what", "when", "where", "which", "how", "why", "who", "all", "any", "some", "more",
    "most", "into", "about", "over", "then", "than", "also", "just", "very", "here",
    "there", "only", "like", "let", "one", "two", "part", "lecture", "slides", "page",
    "berkeley", "instructor", "sergey", "levine", "example", "using", "based", "case",
}


def extract_term_tag(text: str) -> str | None:
    m = TERM_RE.search(text or "")
    if not m:
        return None
    if m.group(1) and m.group(2):
        return f"{m.group(1).lower()}_{m.group(2)}"
    if m.group(3) and m.group(4):
        season_map = {"sp": "spring", "fa": "fall", "wi": "winter", "su": "summer"}
        return f"{season_map[m.group(3).lower()]}_20{m.group(4)}"
    return None


def _top_keywords(text: str, limit: int = 40) -> set[str]:
    words = re.findall(r"[a-zA-Z]{4,}", (text or "").lower())
    freq: dict[str, int] = {}
    for w in words:
        if w not in STOPWORDS:
            freq[w] = freq.get(w, 0) + 1
    ranked = sorted(freq.items(), key=lambda kv: (-kv[1], kv[0]))
    return {w for w, _ in ranked[:limit]}


def check_material_video_alignment(
    *,
    slides_text: str,
    slides_source_hint: str,
    video_title: str,
    transcript_text: str,
    video_source_hint: str = "",
) -> dict[str, Any]:
    """Return an alignment report with term-match status, keyword overlap, and warnings."""
    slides_term = extract_term_tag(slides_source_hint + " " + slides_text[:1000])
    video_term = extract_term_tag(video_source_hint + " " + video_title + " " + transcript_text[:1000])

    warnings: list[str] = []
    term_match = True
    if slides_term and video_term and slides_term != video_term:
        term_match = False
        warnings.append(
            f"TERM MISMATCH: slides appear to be from '{slides_term}' while video is from '{video_term}'!"
        )

    slide_kw = _top_keywords(slides_text, limit=35)
    video_kw = _top_keywords(video_title + " " + transcript_text, limit=80)
    shared = sorted(slide_kw & video_kw)
    overlap_ratio = round(len(shared) / max(1, len(slide_kw)), 3)

    if not transcript_text.strip():
        warnings.append("EMPTY TRANSCRIPT: cannot verify spoken content alignment.")
    elif overlap_ratio < 0.25:
        warnings.append(
            f"LOW CONTENT OVERLAP ({overlap_ratio:.0%}): slides and video may belong to different lectures or editions."
        )

    return {
        "aligned": term_match and overlap_ratio >= 0.25 and bool(transcript_text.strip()),
        "slides_term": slides_term,
        "video_term": video_term,
        "term_match": term_match,
        "keyword_overlap": overlap_ratio,
        "shared_keywords": shared[:15],
        "warnings": warnings,
    }


def check_files_alignment(
    slides_json: Path,
    transcript_json: Path,
    slides_source_hint: str = "",
) -> dict[str, Any]:
    slides = json.loads(slides_json.read_text(encoding="utf-8"))
    slides_text = "\n".join(s.get("text", "") for s in slides)
    tr = json.loads(transcript_json.read_text(encoding="utf-8"))
    segs = tr.get("segments", tr) if isinstance(tr, dict) else tr
    transcript_text = " ".join(s.get("text", "") for s in segs) if isinstance(segs, list) else ""
    video_title = tr.get("video_title", "") if isinstance(tr, dict) else ""
    video_url = tr.get("video_url", "") if isinstance(tr, dict) else ""
    return check_material_video_alignment(
        slides_text=slides_text,
        slides_source_hint=slides_source_hint or str(slides_json),
        video_title=video_title,
        transcript_text=transcript_text,
        video_source_hint=video_url,
    )
