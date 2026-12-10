"""
Human-Flow Two-Stage Note Writer (Anti-AI-Slop + Anti-Template Rigidity)
------------------------------------------------------------------------
Key insight from comparing AI notes vs top human notes (e.g. Berkeley CS 285 RL-notes):
  Level-1 AI slop: vague meta-summaries ("In this video the professor introduces...").
  Level-2 AI rigidity: forcing every subsection into identical Motivation/Definition/
                       Callout/Takeaway boxes, bold-colon bullet bloat, and redundant
                       screenshots that duplicate LaTeX equations.
  Level-3 Human-flow:  follows the teacher's live train of thought, varies paragraph
                       length naturally, drops crisp inline parenthetical insights
                       ("注：这里记号上其实有歧义，需要自己意会"), weaves in the
                       teacher's spoken aha-moments, and embeds visuals ONLY where a
                       diagram/photo genuinely beats prose.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import yaml
from openai import OpenAI

from knowscribe.synthesis.course_memory import load_course_memory, update_course_memory
from knowscribe.synthesis.insight_miner import extract_spoken_anchors

HUMAN_FLOW_STYLE_GUIDE = """
ANTI-TEMPLATE / HUMAN-FLOW WRITING RULES (STRICT):
1. Write like a sharp student/TA crafting clean study notes (e.g., Berkeley CS 285 RL-notes), NOT a corporate AI assistant.
2. NEVER force every subsection into the same rigid sub-heading template (avoid repeating identical "Motivation / Definition / Intuition / Pitfalls" checklists in every section). Let the natural logic of the concept dictate structure.
3. Vary paragraph rhythm: if an equation is obvious, one crisp sentence ("这就是一个简单的矩阵乘法") is far better than a 4-bullet list. When a subtle trap or notation abuse appears, use a natural inline parenthetical remark ("（注意：这里记号其实省略了时间下标 $t$，需要自己意会）") instead of spamming Callout boxes.
4. Minimize `---` horizontal rules and `> [!warning]` / `> [!tip]` callout boxes (at most 1-2 per entire lecture, ONLY for truly critical beginner clarifications that were NOT in the original lecture).
5. Preserve the instructor's spoken pedagogical gold (real-world analogies, "why naive X breaks", live caveats, trade-offs) woven smoothly into the exposition.
6. Embed slide/video images SPARSELY and PURPOSEFULLY — only where a visual diagram, architecture plot, form comparison, chart, or sheet music genuinely communicates what text/LaTeX cannot.
7. All titles and section headings MUST be in clean English; prose in clear Chinese with natural technical terms kept in English (e.g., off-policy, sample efficiency, covariate shift).
8. NEVER repeatedly attribute statements to the speaker in body prose (avoid "XX说 / XX强调 / XX给出 / UP主认为 / 本视频介绍了"). Keep creator attribution strictly in YAML frontmatter / source header, and write the body directly as objective subject-matter prose.
9. When embedding real video keyframes (non-slide videos), ALWAYS place a clickable timestamp jump link directly beneath each image (e.g., `[▶ 03:02](https://www.bilibili.com/video/BV.../?t=182)` or `[▶ 12:30](https://youtu.be/...?t=750)`).
"""


def load_profile(profile_path: Path) -> dict[str, Any]:
    return yaml.safe_load(profile_path.read_text(encoding="utf-8"))


def run_two_stage_synthesis(
    *,
    profile_path: Path,
    slides_json: Path | None,
    transcript_json: Path | None,
    out_md: Path,
    memory_path: Path,
    assets_prefix: str = "assets",
) -> Path:
    api_key = os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("LLM_BASE_URL", "https://api.deepseek.com/v1")
    model = os.getenv("LLM_MODEL", "deepseek-chat")
    if not api_key:
        raise RuntimeError("Missing LLM_API_KEY. Copy .env.example to .env and configure your model key.")

    client = OpenAI(api_key=api_key, base_url=base_url)
    profile = load_profile(profile_path)
    memory = load_course_memory(memory_path)

    slides = json.loads(slides_json.read_text(encoding="utf-8")) if slides_json and slides_json.exists() else []
    raw_tr = json.loads(transcript_json.read_text(encoding="utf-8")) if transcript_json and transcript_json.exists() else {}
    segments = raw_tr.get("segments", raw_tr) if isinstance(raw_tr, dict) else raw_tr
    if not isinstance(segments, list):
        segments = []

    spoken_anchors = extract_spoken_anchors(segments)
    slides_text = "\n\n".join(f"[Slide {s['page']}]\n{s['text']}" for s in slides)
    transcript_text = "\n".join(f"[{s.get('start', '')}] {s.get('text', '')}" for s in segments)
    anchors_text = "\n".join(f"[{a['start']}-{a['end']}] {a['excerpt']}" for a in spoken_anchors)

    # Stage 1: Outline + Visual/Spoken Anchor Plan
    s1_prompt = f"""Plan a human-flow, textbook-grade study note for domain profile: {profile['name']}.
Partition the lecture into 3 to 6 natural logical sections (English titles).
Only pick `key_visual_pages` that contain diagrams/charts/figures that prose/LaTeX cannot replace.

Previous course notation memory:
{json.dumps(memory.get('notation_table', {}), ensure_ascii=False)}

Output STRICT JSON:
{{
  "lecture_title_en": "...",
  "one_line_motivation_zh": "...",
  "new_notations": {{"symbol": "meaning"}},
  "open_questions": ["..."],
  "sections": [
    {{
      "section_title_en": "...",
      "slide_pages": [1, 2],
      "key_visual_pages": [2],
      "must_preserve_spoken_insights": ["..."]
    }}
  ]
}}

=== SLIDES ===
{slides_text[:28000]}

=== HIGH-SIGNAL SPOKEN INSIGHTS ===
{anchors_text[:14000]}

=== FULL TRANSCRIPT EXCERPT ===
{transcript_text[:18000]}
"""
    s1 = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": s1_prompt}],
        response_format={"type": "json_object"},
        temperature=0.2,
    )
    plan = json.loads(s1.choices[0].message.content)

    # Stage 2: Natural Human-Flow Section Writing
    slides_by_page = {s["page"]: s["text"] for s in slides}
    parts: list[str] = [f"# {plan['lecture_title_en']}\n"]

    for sec in plan.get("sections", []):
        sec_slides = "\n\n".join(f"[Slide {p}]\n{slides_by_page.get(p, '')}" for p in sec.get("slide_pages", []))
        embeds = [f"![[{assets_prefix}/slide_{p:02d}.png]]" for p in sec.get("key_visual_pages", [])]
        s2_prompt = f"""Write the section `## {sec['section_title_en']}` of this study note.

{HUMAN_FLOW_STYLE_GUIDE}

DOMAIN PROFILE ({profile['name']}):
{json.dumps(profile['writing_rules'], ensure_ascii=False)}

MUST WEAVE IN THESE SPOKEN TEACHER INSIGHTS:
{json.dumps(sec.get('must_preserve_spoken_insights', []), ensure_ascii=False)}

OPTIONAL DIAGRAM EMBEDS (use only if truly informative):
{json.dumps(embeds, ensure_ascii=False)}

=== SLIDES FOR THIS SECTION ===
{sec_slides}

=== SPOKEN ANCHORS & TRANSCRIPT ===
{anchors_text[:10000]}
{transcript_text[:12000]}
"""
        s2 = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": s2_prompt}],
            temperature=0.3,
        )
        parts.append(s2.choices[0].message.content.strip())

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n\n".join(parts) + "\n", encoding="utf-8")

    update_course_memory(
        memory_path,
        lecture_file=out_md.name,
        lecture_title=plan["lecture_title_en"],
        motivation=plan.get("one_line_motivation_zh", ""),
        new_notations=plan.get("new_notations", {}),
        open_questions=plan.get("open_questions", []),
    )
    return out_md
