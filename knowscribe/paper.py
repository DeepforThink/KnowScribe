"""ArXiv Paper PDF + Explainer Video Joint Compiler (`knowscribe run-paper`)."""

from __future__ import annotations

import json
import os
import re
import xml.etree.ElementTree as ET
from datetime import date
from pathlib import Path
from typing import Any, Callable

import requests
from openai import OpenAI

from knowscribe.diagnostics import format_actionable_error
from knowscribe.ingestors.alignment import check_files_alignment
from knowscribe.ingestors.media_fetcher import fetch_transcript_resilient, save_transcript
from knowscribe.perception.slide_processor import extract_pdf_slides
from knowscribe.pipeline import (
    build_video_jump_url,
    generate_concept_graph_section,
    normalize_obsidian_latex,
)
from knowscribe.quality.auditor import audit_note
from knowscribe.synthesis.insight_miner import extract_spoken_anchors
from knowscribe.synthesis.note_writer import HUMAN_FLOW_STYLE_GUIDE, load_profile
from knowscribe.utils import load_dotenv_file

ARXIV_ID_RE = re.compile(r"(?:arxiv\.org/(?:abs|pdf)/|arxiv:)?(\d{4}\.\d{4,5}(?:v\d+)?)", re.I)


def extract_arxiv_id(url_or_id: str) -> str | None:
    """Extract canonical ArXiv identifier (e.g., `2410.24164`) from a URL or ID string."""
    m = ARXIV_ID_RE.search(url_or_id.strip())
    return m.group(1) if m else None


def fetch_arxiv_metadata(arxiv_id: str) -> dict[str, Any]:
    """Fetch paper title, authors, abstract, and PDF URL from the official ArXiv Atom API."""
    api_url = f"https://export.arxiv.org/api/query?id_list={arxiv_id}"
    resp = requests.get(api_url, timeout=25, headers={"User-Agent": "KnowScribe/0.7"})
    resp.raise_for_status()

    ns = {"atom": "http://www.w3.org/2005/Atom"}
    root = ET.fromstring(resp.text)
    entry = root.find("atom:entry", ns)
    if entry is None:
        raise RuntimeError(f"ArXiv paper not found: {arxiv_id}")

    title = re.sub(r"\s+", " ", (entry.findtext("atom:title", "", ns) or "")).strip()
    abstract = re.sub(r"\s+", " ", (entry.findtext("atom:summary", "", ns) or "")).strip()
    published = (entry.findtext("atom:published", "", ns) or "")[:10]
    authors = [
        re.sub(r"\s+", " ", (a.findtext("atom:name", "", ns) or "")).strip()
        for a in entry.findall("atom:author", ns)
    ]
    return {
        "arxiv_id": arxiv_id,
        "title": title or f"arXiv:{arxiv_id}",
        "authors": authors,
        "abstract": abstract,
        "published": published,
        "abs_url": f"https://arxiv.org/abs/{arxiv_id}",
        "pdf_url": f"https://arxiv.org/pdf/{arxiv_id}.pdf",
    }


def download_arxiv_pdf(pdf_url: str, dest: Path) -> Path:
    if dest.is_file() and dest.stat().st_size > 1000:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    resp = requests.get(pdf_url, timeout=60, headers={"User-Agent": "KnowScribe/0.7"})
    resp.raise_for_status()
    dest.write_bytes(resp.content)
    return dest


def run_paper_pipeline(
    paper_source: str,
    *,
    out_md: Path,
    work_dir: Path,
    video_url: str | None = None,
    local_pdf: Path | None = None,
    profile_path: Path | None = None,
    max_pages: int = 18,
    include_concept_graph: bool = True,
    cookies_from_browser: str | None = None,
    llm_client: OpenAI | None = None,
    llm_model: str | None = None,
    progress_cb: Callable[[str, str], None] | None = None,
) -> dict[str, Any]:
    """Jointly compile an ArXiv/local PDF paper and an optional explainer video into one mastery note."""
    load_dotenv_file()
    emit = progress_cb or (lambda _s, _m: None)

    api_key = os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("LLM_BASE_URL", "https://api.deepseek.com/v1")
    model = llm_model or os.getenv("LLM_MODEL", "deepseek-chat")
    if llm_client is None:
        if not api_key:
            raise RuntimeError(format_actionable_error("Missing LLM_API_KEY."))
        llm_client = OpenAI(api_key=api_key, base_url=base_url)

    work_dir.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    slug = out_md.stem.lower()
    assets_dir = out_md.parent / "assets" / slug
    assets_dir.mkdir(parents=True, exist_ok=True)
    assets_prefix = f"assets/{slug}"

    arxiv_id = extract_arxiv_id(paper_source)
    if local_pdf and local_pdf.is_file():
        pdf_path = local_pdf
        meta = {
            "arxiv_id": arxiv_id or "",
            "title": local_pdf.stem.replace("_", " ").replace("-", " "),
            "authors": [],
            "abstract": "",
            "published": "",
            "abs_url": paper_source if paper_source.startswith("http") else "",
            "pdf_url": str(local_pdf),
        }
    elif arxiv_id:
        emit("fetching_paper", f"Fetching ArXiv metadata & PDF for {arxiv_id}")
        meta = fetch_arxiv_metadata(arxiv_id)
        pdf_path = download_arxiv_pdf(meta["pdf_url"], work_dir / f"{arxiv_id}.pdf")
    else:
        raise ValueError(f"Provide a valid ArXiv URL/ID (e.g., 2410.24164) or --pdf path (got: {paper_source})")

    emit("extracting_pdf", f"Extracting paper text & vector pages from {pdf_path.name}")
    pages_json = work_dir / "paper_pages.json"
    pages = extract_pdf_slides(pdf_path, pages_json, render_dir=assets_dir, scale=1.6)[:max_pages]
    paper_text = "\n\n".join(f"[Page {p['page']}]\n{p['text']}" for p in pages)

    segments: list[dict[str, Any]] = []
    anchors_text = ""
    alignment_report: dict[str, Any] | None = None
    if video_url:
        emit("transcribing", f"Fetching explainer video transcript: {video_url}")
        tr = fetch_transcript_resilient(
            video_url,
            work_dir / "audio",
            cookies_from_browser=cookies_from_browser,
            allow_audio_fallback=True,
        )
        segments = tr.get("segments", [])
        if segments:
            tr_json = work_dir / "video_transcript.json"
            save_transcript(tr, tr_json)
            alignment_report = check_files_alignment(pages_json, tr_json, slides_source_hint=meta["title"])
            anchors = extract_spoken_anchors(segments)
            anchors_text = "\n".join(f"[{a['start']}-{a['end']}] {a['excerpt']}" for a in anchors)

    tr_lines = "\n".join(
        f"[{s.get('start', '')} / jump={build_video_jump_url(video_url, float(s.get('start_sec', 0)))}] {s.get('text', '')}"
        for s in segments
    ) if video_url and segments else ""

    profile = load_profile(profile_path) if profile_path and profile_path.is_file() else None
    profile_hint = f"Domain profile: {profile['name']} — {profile.get('writing_rules', {})}" if profile else ""

    emit("planning", "Planning paper + video deep-read structure & selecting key figure pages")
    s1_prompt = f"""Plan a rigorous, publication-grade deep-read study note fusing a research paper with an explainer walkthrough (if provided).
Paper Title: {meta['title']}
Authors: {', '.join(meta['authors'][:6])}
Abstract: {meta['abstract']}

Choose 4 to 6 clean English sections (e.g. Problem & Core Bottleneck, Method & Mathematical Formulation, Key Experiments & Ablations, Practical Intuition & Limitations) and pick ONLY the 2 to 4 PDF page numbers (`key_visual_pages`) that contain essential architecture diagrams or headline result tables.

Output STRICT JSON:
{{
  "title_en": "Concise English note title",
  "tags": ["paper-tag-1", "paper-tag-2"],
  "sections": [
    {{
      "section_title_en": "English Section Heading",
      "paper_pages": [1, 2],
      "key_visual_pages": [2],
      "spoken_focus": "key intuition or caveat from the explainer video to weave in (if any)"
    }}
  ]
}}

=== PAPER PAGES (TRUNCATED) ===
{paper_text[:28000]}

=== VIDEO SPOKEN ANCHORS ===
{anchors_text[:8000]}
"""
    r1 = llm_client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": s1_prompt}],
        response_format={"type": "json_object"},
        temperature=0.2,
    )
    plan = json.loads(r1.choices[0].message.content or "{}")

    emit("writing", f"Synthesizing {len(plan.get('sections', []))} fused paper + video sections")
    pages_by_num = {p["page"]: p["text"] for p in pages}
    note_title = str(plan.get("title_en") or meta["title"])
    tags = ["knowscribe", "paper-reading"] + [
        re.sub(r"[^a-z0-9-]+", "-", str(t).lower()).strip("-")
        for t in (plan.get("tags") or [])
        if str(t).strip()
    ]
    tags = list(dict.fromkeys(t for t in tags if t))

    authors_line = ", ".join(meta["authors"][:6]) + (" et al." if len(meta["authors"]) > 6 else "")
    header_links = []
    if meta.get("abs_url"):
        header_links.append(f"Paper: [{meta['arxiv_id'] or 'arXiv'}]({meta['abs_url']})")
    if video_url:
        header_links.append(f"Explainer Video: [{video_url}]({video_url})")

    frontmatter = (
        f"---\n"
        f"title: \"{note_title}\"\n"
        f"arxiv_id: \"{meta['arxiv_id']}\"\n"
        f"authors: \"{authors_line}\"\n"
        f"paper_url: \"{meta['abs_url']}\"\n"
        f"video_url: \"{video_url or ''}\"\n"
        f"mode: \"paper-video-fusion\"\n"
        f"created: \"{date.today().isoformat()}\"\n"
        f"tags:\n"
        + "\n".join(f"  - {t}" for t in tags[:10])
        + "\n---\n\n"
    )
    parts: list[str] = [
        frontmatter + f"# {note_title}\n\n" + (" · ".join(header_links) + "\n" if header_links else ""),
    ]

    for sec in plan.get("sections", []):
        sec_pages = "\n\n".join(f"[Page {p}]\n{pages_by_num.get(p, '')}" for p in sec.get("paper_pages", []))
        embeds = [f"![[{assets_prefix}/slide_{int(p):02d}.png]]" for p in sec.get("key_visual_pages", [])]
        s2_prompt = f"""Write the Markdown section `## {sec['section_title_en']}` of this research-paper deep-read note.

{HUMAN_FLOW_STYLE_GUIDE}
{profile_hint}

PAPER + VIDEO FUSION RULES:
- Use Obsidian-native LaTeX (`$...$` inline, `$$...$$` display) to preserve exact definitions, loss functions, and theorems from the paper.
- Embed ONLY the provided `![[assets/...]]` figure pages where they add real visual clarity.
- When weaving in spoken intuition/caveats from the explainer video transcript, attach exact clickable `[▶ MM:SS](<jump_url>)` links where helpful — NEVER use speaker-attribution slop ("视频提到 / UP主说 / 作者在视频里强调").
- 100% clean English headings (`#`–`####`); crisp Chinese body prose with English technical terms.

AVAILABLE VECTOR FIGURE EMBEDS:
{json.dumps(embeds, ensure_ascii=False)}

SPOKEN FOCUS TO INTEGRATE:
{sec.get('spoken_focus', '')}

=== RELEVANT PAPER PAGES ===
{sec_pages[:14000]}

=== EXPLAINER VIDEO TRANSCRIPT (WITH JUMP URLS) ===
{tr_lines[:10000]}
"""
        r2 = llm_client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": s2_prompt}],
            temperature=0.25,
        )
        parts.append((r2.choices[0].message.content or "").strip())

    draft_md = normalize_obsidian_latex("\n\n".join(parts).rstrip())
    if include_concept_graph:
        emit("concept_graph", "Generating paper Concept Relationship Graph")
        try:
            g_sec = generate_concept_graph_section(draft_md, client=llm_client, model=model)
            if g_sec:
                draft_md = draft_md + "\n\n" + g_sec
        except Exception:
            pass

    out_md.write_text(draft_md + "\n", encoding="utf-8")
    emit("auditing", "Auditing note and pruning unreferenced rendered PDF pages")
    report = audit_note(
        out_md,
        assets_dir=assets_dir,
        require_timestamp_links=False,
        prune_orphans=True,
    )
    emit("done", f"Saved fused paper deep-read note -> {out_md}")
    return {
        "note": str(out_md),
        "arxiv_id": meta["arxiv_id"],
        "title": note_title,
        "video_url": video_url,
        "alignment": alignment_report,
        "audit": report,
    }
