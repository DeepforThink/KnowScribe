"""
Concept-Anchored Spoken-Insight Miner
-------------------------------------
Not every minute of a lecture transcript is equally valuable. Great teachers
distinguish themselves in the brief moments right around key concepts:
  - Why a seemingly obvious approach fails
  - Subtle notation abuses textbooks gloss over
  - Real-world analogies, failure modes, and "why we actually care"
  - Spontaneous Q&A clarifications

This module extracts high-signal spoken pedagogical snippets anchored around
each concept/timestamp before Stage 2 note writing.
"""

from __future__ import annotations

import re
from typing import Any

# Pedagogical trigger cues (English & Chinese) signaling high-value teacher explanations
PEDAGOGICAL_CUES = re.compile(
    r"(?i)\b("
    r"intuition|subtle|careful|mistake|pitfall|trick|why do we|why does|"
    r"turns out|in practice|caveat|crucial|important to note|common misconception|"
    r"notice that|do you see why|what goes wrong|the reason is|think about it as|"
    r"analogous|trade-?off|fail|breaks down|doesn't work|actually"
    r")\b|"
    r"(直觉|本质|误区|坑|代偿|注意|为什么|关键在于|实战中|反过来|容易搞混|前提|失效)"
)


def extract_spoken_anchors(
    segments: list[dict[str, Any]],
    context_window: int = 3,
    max_anchors: int = 40,
) -> list[dict[str, Any]]:
    """
    Scan timestamped transcript segments and pull compact local windows around
    pedagogical cue phrases so downstream synthesis prioritizes teacher insights
    over filler chatter.
    """
    if not segments:
        return []

    hits: list[int] = [i for i, seg in enumerate(segments) if PEDAGOGICAL_CUES.search(seg.get("text", ""))]
    merged_ranges: list[tuple[int, int]] = []
    for idx in hits:
        lo = max(0, idx - context_window)
        hi = min(len(segments) - 1, idx + context_window)
        if merged_ranges and lo <= merged_ranges[-1][1] + 1:
            merged_ranges[-1] = (merged_ranges[-1][0], max(merged_ranges[-1][1], hi))
        else:
            merged_ranges.append((lo, hi))

    anchors: list[dict[str, Any]] = []
    for lo, hi in merged_ranges[:max_anchors]:
        text = " ".join(segments[j].get("text", "") for j in range(lo, hi + 1))
        anchors.append(
            {
                "start": segments[lo].get("start", "00:00:00"),
                "end": segments[hi].get("start", "00:00:00"),
                "excerpt": text.strip(),
            }
        )
    return anchors
