"""Standalone, agent-free end-to-end CLI pipeline (`knowscribe run`)."""

from __future__ import annotations

import base64
import concurrent.futures
import json
import os
import re
import subprocess
import sys
from datetime import date
from pathlib import Path
from typing import Any, Callable

from openai import OpenAI

from knowscribe.diagnostics import format_actionable_error
from knowscribe.exporters import export_vault
from knowscribe.exporters.graph import sanitize_mermaid_label
from knowscribe.ingestors.local_asr import is_local_asr_available, transcribe_video_local_asr
from knowscribe.ingestors.media_fetcher import (
    extract_youtube_id,
    fetch_tier1_youtube_api,
    fetch_tier2_ytdlp_subs,
    format_jump_label,
    transcribe_audio_cloud_asr,
)
from knowscribe.perception.visual_judge import extract_and_verify_keyframe
from knowscribe.quality.auditor import audit_note
from knowscribe.synthesis.course_memory import load_course_memory, update_course_memory
from knowscribe.synthesis.insight_miner import extract_spoken_anchors
from knowscribe.synthesis.note_writer import (
    HUMAN_FLOW_STYLE_GUIDE,
    SYNTHESIS_MODES,
    append_wiki_log,
    load_profile,
)
from knowscribe.utils import get_ffmpeg_binary, load_dotenv_file

BVID_RE = re.compile(r"(BV[0-9A-Za-z]{10})")


def build_video_jump_url(source_url: str, seconds: float) -> str:
    sec = max(0, int(round(seconds)))
    m_bv = BVID_RE.search(source_url)
    if m_bv:
        return f"https://www.bilibili.com/video/{m_bv.group(1)}/?t={sec}"
    yt_id = extract_youtube_id(source_url)
    if yt_id:
        return f"https://youtu.be/{yt_id}?t={sec}"
    sep = "&" if "?" in source_url else "?"
    return f"{source_url}{sep}t={sec}"


def download_video_and_info(video_url: str, work_dir: Path, cookies_from_browser: str | None = None) -> tuple[Path, dict[str, Any]]:
    """Download <=720p MP4 and `.info.json` metadata via yt-dlp + bundled ffmpeg."""
    work_dir.mkdir(parents=True, exist_ok=True)
    video_path = work_dir / "video.mp4"
    info_path = work_dir / "video.info.json"

    if not video_path.exists() or video_path.stat().st_size < 100_000:
        cmd = [
            sys.executable,
            "-m",
            "yt_dlp",
            "--ffmpeg-location",
            get_ffmpeg_binary(),
            "-f",
            "bestvideo[height<=720][ext=mp4]+bestaudio[ext=m4a]/best[height<=720][ext=mp4]/best[height<=720]/best",
            "--merge-output-format",
            "mp4",
            "--write-info-json",
            "--no-playlist",
            "--retries",
            "5",
            "-o",
            str(work_dir / "video.%(ext)s"),
        ]
        if cookies_from_browser:
            cmd.extend(["--cookies-from-browser", cookies_from_browser])
        cmd.append(video_url)
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0 or not video_path.exists():
            raise RuntimeError(format_actionable_error(f"Video download failed: {(res.stderr or res.stdout)[-400:]}"))

    info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else {}
    return video_path, info


def split_audio_chunks(video_path: Path, chunks_dir: Path, chunk_sec: int = 360) -> list[Path]:
    """Split video audio track into compact mono MP3 chunks via bundled ffmpeg."""
    chunks_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(chunks_dir.glob("chunk_*.mp3"))
    if existing:
        return existing
    cmd = [
        get_ffmpeg_binary(),
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(video_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-b:a",
        "24k",
        "-f",
        "segment",
        "-segment_time",
        str(chunk_sec),
        "-reset_timestamps",
        "1",
        str(chunks_dir / "chunk_%02d.mp3"),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        raise RuntimeError(f"Audio chunk split failed: {res.stderr[-300:]}")
    return sorted(chunks_dir.glob("chunk_*.mp3"))


def transcribe_chunk_multimodal_llm(
    chunk_path: Path,
    *,
    offset_sec: int,
    client: OpenAI,
    model: str,
) -> list[dict[str, Any]]:
    """Transcribe a mono MP3 chunk using a multimodal OpenAI-compatible model (e.g. Gemini 2.5 Flash)."""
    b64_audio = base64.b64encode(chunk_path.read_bytes()).decode("ascii")
    prompt = (
        "Transcribe this Chinese/English instructional audio accurately, preserving all domain terminology, "
        "exact numbers, anatomical/technical terms, and formulas. "
        "Output STRICT JSON: {\"segments\": [{\"offset_sec\": <int seconds from start of THIS clip>, \"text\": \"...\"}]}. "
        "Group into coherent 15-30 second timestamped segments."
    )
    resp = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "input_audio", "input_audio": {"data": b64_audio, "format": "mp3"}},
                ],
            }
        ],
        response_format={"type": "json_object"},
        temperature=0.1,
    )
    try:
        data = json.loads(resp.choices[0].message.content or "")
    except (json.JSONDecodeError, TypeError, ValueError):
        return []
    if not isinstance(data, dict):
        return []
    out: list[dict[str, Any]] = []
    for seg in data.get("segments", []):
        abs_sec = offset_sec + max(0, int(seg.get("offset_sec", 0)))
        txt = str(seg.get("text", "")).strip()
        if txt:
            out.append({"start": format_jump_label(abs_sec), "start_sec": abs_sec, "text": txt})
    return out


def transcribe_video_resilient(
    source_url: str,
    video_path: Path,
    work_dir: Path,
    *,
    client: OpenAI,
    audio_model: str,
    chunk_sec: int = 360,
    cookies_from_browser: str | None = None,
) -> dict[str, Any]:
    """Obtain full timestamped transcript via platform captions -> Cloud ASR -> Multimodal Audio LLM."""
    tr_path = work_dir / "transcript.json"
    if tr_path.exists():
        cached = json.loads(tr_path.read_text(encoding="utf-8"))
        if cached.get("segments"):
            return cached

    # 1. Try YouTube / platform subtitles first
    segs = fetch_tier1_youtube_api(source_url)
    if segs:
        res = {"source": "tier1_youtube_api", "segments": segs}
        tr_path.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        return res

    segs = fetch_tier2_ytdlp_subs(source_url, work_dir / "subs", cookies_from_browser=cookies_from_browser)
    if segs:
        res = {"source": "tier2_ytdlp_subs", "segments": segs}
        tr_path.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        return res

    # 2. Prefer local offline SenseVoiceSmall (sherpa-onnx) when no Cloud ASR key is set
    use_cloud_asr = bool(os.getenv("ASR_API_KEY"))
    if not use_cloud_asr and is_local_asr_available():
        all_segs = transcribe_video_local_asr(video_path, work_dir)
        res = {"source": "tier3_local_sherpa_sensevoice", "segments": all_segs}
        tr_path.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
        return res

    # 3. Fallback: Split local audio into parallel chunks for Cloud ASR or Multimodal Audio LLM
    chunks = split_audio_chunks(video_path, work_dir / "audio_chunks", chunk_sec=chunk_sec)

    def _run_chunk(idx_chunk: tuple[int, Path]) -> list[dict[str, Any]]:
        idx, cpath = idx_chunk
        offset = idx * chunk_sec
        if use_cloud_asr:
            raw_segs = transcribe_audio_cloud_asr(cpath) or []
            shifted: list[dict[str, Any]] = []
            for s in raw_segs:
                abs_sec = offset + int(round(float(s.get("start_sec", 0))))
                shifted.append({"start": format_jump_label(abs_sec), "start_sec": abs_sec, "text": s["text"]})
            return shifted
        return transcribe_chunk_multimodal_llm(cpath, offset_sec=offset, client=client, model=audio_model)

    all_segs: list[dict[str, Any]] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(4, max(1, len(chunks)))) as ex:
        for chunk_segs in ex.map(_run_chunk, list(enumerate(chunks))):
            all_segs.extend(chunk_segs)

    all_segs.sort(key=lambda x: x.get("start_sec", 0))
    res = {"source": "tier3_cloud_asr" if use_cloud_asr else "tier3_multimodal_audio_llm", "segments": all_segs}
    tr_path.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    return res


def _format_visual_markdown(frames: list[dict[str, Any]], *, assets_prefix: str, source_url: str) -> str:
    """Format verified keyframes into aspect-ratio-aware Obsidian Markdown tables with `?t=` jump links."""
    if not frames:
        return ""
    blocks: list[str] = []
    i = 0
    while i < len(frames):
        f1 = frames[i]
        width1 = 260 if f1["orientation"] == "vertical" else 560
        # Pair consecutive vertical frames side-by-side when both share a pair_group or are consecutive vertical shots
        if i + 1 < len(frames) and f1["orientation"] == "vertical" and frames[i + 1]["orientation"] == "vertical":
            f2 = frames[i + 1]
            lbl1 = f1.get("label_en") or f1["path"].stem.replace("_", " ").title()
            lbl2 = f2.get("label_en") or f2["path"].stem.replace("_", " ").title()
            u1 = build_video_jump_url(source_url, f1["timestamp_sec"])
            u2 = build_video_jump_url(source_url, f2["timestamp_sec"])
            t1 = format_jump_label(f1["timestamp_sec"])
            t2 = format_jump_label(f2["timestamp_sec"])
            blocks.append(
                f"| {lbl1} | {lbl2} |\n"
                f"| :---: | :---: |\n"
                f"| ![[{assets_prefix}/{f1['path'].name}\\|260]] | ![[{assets_prefix}/{f2['path'].name}\\|260]] |\n"
                f"| [▶ {t1}]({u1}) {f1['caption_zh']} | [▶ {t2}]({u2}) {f2['caption_zh']} |"
            )
            i += 2
            continue

        lbl = f1.get("label_en") or f1["path"].stem.replace("_", " ").title()
        url = build_video_jump_url(source_url, f1["timestamp_sec"])
        t_lbl = format_jump_label(f1["timestamp_sec"])
        blocks.append(
            f"| {lbl} |\n"
            f"| :---: |\n"
            f"| ![[{assets_prefix}/{f1['path'].name}\\|{width1}]] |\n"
            f"| [▶ {t_lbl}]({url}) {f1['caption_zh']} |"
        )
        i += 1
    return "\n\n".join(blocks)


def normalize_obsidian_latex(markdown: str) -> str:
    """Convert `\\[ ... \\]` and `\\( ... \\)` to Obsidian-native `$$ ... $$` and `$ ... $`."""
    text = re.sub(r"\\\[\s*\n?(.*?)\n?\s*\\\]", lambda m: f"$$\n{m.group(1).strip()}\n$$", markdown, flags=re.S)
    text = re.sub(r"\\\(\s*(.*?)\s*\\\)", lambda m: f"${m.group(1).strip()}$", text)
    return text


def generate_concept_graph_section(note_markdown: str, *, client: OpenAI, model: str) -> str:
    """Distill 6-10 core concepts and causal/dependency edges into a guaranteed-valid Mermaid block."""
    prompt = f"""From the study note below, extract the 6 to 10 most important concepts and their causal, dependency, or contrast relationships (NOT a table of contents!).
Keep labels concise (English or Chinese, <= 24 chars each).

Output STRICT JSON:
{{
  "nodes": [{{"id": "C1", "label": "Concept A"}}],
  "edges": [{{"from": "C1", "to": "C2", "label": "causes / requires / contrasts"}}]
}}

=== STUDY NOTE ===
{note_markdown[:18000]}
"""
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        response_format={"type": "json_object"},
        temperature=0.2,
    )
    try:
        data = json.loads(resp.choices[0].message.content or "")
    except (json.JSONDecodeError, TypeError, ValueError):
        return ""
    if not isinstance(data, dict):
        return ""
    raw_nodes = data.get("nodes") or []
    raw_edges = data.get("edges") or []
    if not raw_nodes or not raw_edges:
        return ""

    valid_ids: set[str] = set()
    lines = ["## Concept Relationship Graph", "", "```mermaid", "flowchart LR"]
    for idx, n in enumerate(raw_nodes[:12], 1):
        nid = re.sub(r"[^A-Za-z0-9_]", "", str(n.get("id") or f"C{idx}")) or f"C{idx}"
        lbl = sanitize_mermaid_label(str(n.get("label") or nid), max_len=30)
        valid_ids.add(nid)
        lines.append(f'    {nid}["{lbl}"]')

    edge_cnt = 0
    for e in raw_edges[:18]:
        src = re.sub(r"[^A-Za-z0-9_]", "", str(e.get("from") or ""))
        dst = re.sub(r"[^A-Za-z0-9_]", "", str(e.get("to") or ""))
        if src in valid_ids and dst in valid_ids and src != dst:
            lbl = sanitize_mermaid_label(str(e.get("label") or ""), max_len=20)
            if lbl:
                lines.append(f'    {src} -->|"{lbl}"| {dst}')
            else:
                lines.append(f"    {src} --> {dst}")
            edge_cnt += 1
    lines.append("```")
    return "\n".join(lines) if edge_cnt > 0 else ""


def _save_state(state_path: Path, state: dict[str, Any]) -> None:
    state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


def _plan_outline(
    *,
    plan_path: Path,
    profile: dict[str, Any],
    mode: str,
    memory: dict[str, Any],
    chapters: list[dict[str, Any]],
    segments: list[dict[str, Any]],
    anchors: list[dict[str, Any]],
    max_keyframes: int,
    llm_client: OpenAI,
    llm_model: str,
) -> dict[str, Any]:
    if plan_path.exists():
        return json.loads(plan_path.read_text(encoding="utf-8"))
    full_tr_text = "\n".join(f"[{s.get('start', '')} / t={s.get('start_sec', 0)}s] {s.get('text', '')}" for s in segments)
    anchors_text = "\n".join(f"[{a['start']}-{a['end']}] {a['excerpt']}" for a in anchors)
    chapters_text = json.dumps(
        [{"start_sec": int(c.get("start_time", 0)), "title": c.get("title", "")} for c in chapters],
        ensure_ascii=False,
    )
    s1_prompt = f"""Plan a comprehensive, textbook-grade study note for domain profile: {profile['name']}.
{SYNTHESIS_MODES[mode]}

Official chapters (if any): {chapters_text}
Visual priorities: {json.dumps(profile.get('visual_extraction', {}).get('priority_targets', []), ensure_ascii=False)}
Previous notation memory: {json.dumps(memory.get('notation_table', {}), ensure_ascii=False)}

Choose 3 to 6 logical sections with 100% English titles, and pick up to {max_keyframes} high-value visual timestamps (where diagrams, tables, charts, or Wrong-vs-Right form demonstrations actually occur in the video).

Output STRICT JSON:
{{
  "title_en": "Concise English note title",
  "one_line_summary_zh": "1-sentence Chinese thesis (no speaker name)",
  "new_notations": {{"symbol": "meaning"}},
  "sections": [
    {{
      "section_title_en": "English Section Heading",
      "start_sec": 0,
      "end_sec": 300,
      "must_preserve_points": ["exact technical cue, formula, or caveat"],
      "keyframes": [
        {{
          "timestamp_sec": 182,
          "slug": "short_snake_case_name",
          "label_en": "Concise English Label (or ❌ Wrong / ✅ Right label)",
          "visual_goal": "what the frame should show"
        }}
      ]
    }}
  ]
}}

=== HIGH-SIGNAL SPOKEN ANCHORS ===
{anchors_text[:12000]}

=== TIMESTAMPED TRANSCRIPT ===
{full_tr_text[:45000]}
"""
    resp = llm_client.chat.completions.create(
        model=llm_model,
        messages=[{"role": "user", "content": s1_prompt}],
        response_format={"type": "json_object"},
        temperature=0.2,
    )
    plan = json.loads(resp.choices[0].message.content)
    plan_path.write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
    return plan


def _verify_keyframes(
    *,
    plan: dict[str, Any],
    video_path: Path,
    assets_dir: Path,
    domain_targets: list[str],
    max_keyframes: int,
    vlm_client: OpenAI,
    vlm_model: str,
    use_vlm: bool,
) -> dict[int, list[dict[str, Any]]]:
    verified_by_section: dict[int, list[dict[str, Any]]] = {}
    budget = max_keyframes
    for sec_idx, sec in enumerate(plan.get("sections", [])):
        kept: list[dict[str, Any]] = []
        for kf in sec.get("keyframes", []):
            if budget <= 0:
                break
            clean_slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", str(kf.get("slug") or f"frame_{sec_idx}")).strip("_")
            out_png = assets_dir / f"{clean_slug}.png"
            result = extract_and_verify_keyframe(
                video_path,
                timestamp_sec=float(kf.get("timestamp_sec", sec.get("start_sec", 0))),
                out_png=out_png,
                visual_goal=str(kf.get("visual_goal") or kf.get("label_en") or clean_slug),
                domain_targets=domain_targets,
                client=vlm_client,
                model=vlm_model,
                use_vlm=use_vlm,
            )
            if result:
                result["label_en"] = str(kf.get("label_en") or clean_slug.replace("_", " ").title())
                kept.append(result)
                budget -= 1
        verified_by_section[sec_idx] = kept
    return verified_by_section


def _write_sections(
    *,
    plan: dict[str, Any],
    profile: dict[str, Any],
    mode: str,
    source_url: str,
    uploader: str,
    duration_sec: int,
    out_md: Path,
    assets_prefix: str,
    segments: list[dict[str, Any]],
    verified_by_section: dict[int, list[dict[str, Any]]],
    llm_client: OpenAI,
    llm_model: str,
) -> str:
    dur_str = format_jump_label(duration_sec) if duration_sec else "unknown"
    frontmatter = (
        f"---\n"
        f"title: \"{plan.get('title_en', out_md.stem)}\"\n"
        f"creator: \"{uploader or 'Unknown'}\"\n"
        f"profile: \"{profile['id']}\"\n"
        f"mode: \"{mode}\"\n"
        f"source: \"{source_url}\"\n"
        f"duration: \"{dur_str} (standalone CLI pipeline)\"\n"
        f"created: \"{date.today().isoformat()}\"\n"
        f"tags:\n"
        f"  - knowscribe\n"
        f"  - {profile['id'].replace('_', '-')}\n"
        f"---\n"
    )
    parts: list[str] = [
        frontmatter,
        f"# {plan.get('title_en', out_md.stem)}\n\nSource Video: [{source_url} ({dur_str})]({source_url})\n",
    ]
    for sec_idx, sec in enumerate(plan.get("sections", [])):
        s_start = int(sec.get("start_sec", 0))
        s_end = int(sec.get("end_sec", 10**9))
        sec_segs = [s for s in segments if s_start - 15 <= int(s.get("start_sec", 0)) <= s_end + 15]
        sec_tr = "\n".join(f"[{s.get('start', '')} / t={s.get('start_sec', 0)}s] {s.get('text', '')}" for s in (sec_segs or segments))
        visual_md = _format_visual_markdown(verified_by_section.get(sec_idx, []), assets_prefix=assets_prefix, source_url=source_url)
        s2_prompt = f"""Write the Markdown section `## {sec['section_title_en']}` (all headings and subheadings MUST be 100% English; body prose in crisp, natural Chinese).

{SYNTHESIS_MODES[mode]}
{HUMAN_FLOW_STYLE_GUIDE}

DOMAIN RULES ({profile['name']}):
{json.dumps(profile.get('writing_rules', {}), ensure_ascii=False)}

ADDITIONAL CLI FIDELITY RULES:
- Faithfully preserve EVERY concrete number, ratio, food swap, gram weight, calorie equivalence, and practical rule-of-thumb from the transcript (do NOT dilute or lecture against the source's empirical rules with excessive meta-disclaimers).
- Use Obsidian-native LaTeX only (`$...$` inline, `$$...$$` display) — NEVER use `\\(...\\)` or `\\[...\\]`.
- NEVER refer to "the video" in prose (forbidden: "视频中", "视频提到", "视频给出", "视频用"). Write directly as a standalone reference manual.

MUST PRESERVE THESE TECHNICAL POINTS:
{json.dumps(sec.get('must_preserve_points', []), ensure_ascii=False)}

PRE-VERIFIED VISUAL BLOCKS (if non-empty, embed these EXACT Markdown tables verbatim at the most relevant spot in this section — do NOT alter filenames or `?t=` URLs):
{visual_md or '(No visuals for this section)'}

=== SECTION TRANSCRIPT ===
{sec_tr[:18000]}
"""
        resp2 = llm_client.chat.completions.create(
            model=llm_model,
            messages=[{"role": "user", "content": s2_prompt}],
            temperature=0.3,
        )
        sec_text = resp2.choices[0].message.content.strip()
        if visual_md and not any(f["path"].name in sec_text for f in verified_by_section.get(sec_idx, [])):
            sec_text = sec_text + "\n\n" + visual_md
        parts.append(sec_text)
    return normalize_obsidian_latex("\n\n".join(parts).rstrip())


def _audit_and_repair(
    *,
    out_md: Path,
    assets_dir: Path,
    extra_slop_names: list[str],
    llm_client: OpenAI,
    llm_model: str,
) -> dict[str, Any]:
    report = audit_note(
        out_md,
        assets_dir=assets_dir,
        require_timestamp_links=True,
        prune_orphans=True,
        extra_slop_names=extra_slop_names,
    )
    if not report["passed"] and (report["cjk_headings"] or report["slop_hits"]):
        repair_prompt = f"""Fix ONLY the quality violations below in this Markdown note without dropping any technical content, image embeds, or `[▶ MM:SS](...)` links.
Violations to fix:
- CJK headings (translate every heading `#`–`####` to clean English): {report['cjk_headings']}
- Speaker-attribution slop phrases (rewrite directly without speaker attribution): {report['slop_hits']}

Return the full repaired Markdown only (no code fences):

{out_md.read_text(encoding='utf-8')}
"""
        rep = llm_client.chat.completions.create(
            model=llm_model,
            messages=[{"role": "user", "content": repair_prompt}],
            temperature=0.1,
        )
        repaired = normalize_obsidian_latex(rep.choices[0].message.content.strip())
        if repaired.startswith("---"):
            out_md.write_text(repaired + "\n", encoding="utf-8")
        report = audit_note(
            out_md,
            assets_dir=assets_dir,
            require_timestamp_links=True,
            prune_orphans=True,
            extra_slop_names=extra_slop_names,
        )
    return report


def _mark_stage(state: dict[str, Any], state_path: Path, stage: str) -> None:
    if stage not in state["stages"]:
        state["stages"].append(stage)
    _save_state(state_path, state)


def run_standalone_pipeline(
    *,
    source_url: str,
    profile_path: Path,
    out_md: Path,
    work_dir: Path,
    assets_dir: Path | None = None,
    memory_path: Path | None = None,
    mode: str = "textbook",
    use_vlm: bool = True,
    max_keyframes: int = 8,
    include_concept_graph: bool = True,
    export_to: str | None = None,
    export_out: Path | None = None,
    cookies_from_browser: str | None = None,
    local_video: Path | None = None,
    llm_client: OpenAI | None = None,
    vlm_client: OpenAI | None = None,
    progress_cb: Callable[[str, str], None] | None = None,
) -> dict[str, Any]:
    """Execute full agent-free pipeline: ingest -> transcribe -> plan -> VLM frame gate -> write -> audit -> export."""
    load_dotenv_file()
    emit = progress_cb or (lambda _stage, _msg: None)
    if mode not in SYNTHESIS_MODES:
        raise ValueError(f"Unsupported mode {mode!r}. Choose from: {', '.join(SYNTHESIS_MODES)}")

    work_dir.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    final_assets_dir = assets_dir or (out_md.parent / "assets" / out_md.stem.lower())
    final_assets_dir.mkdir(parents=True, exist_ok=True)
    assets_prefix = os.path.relpath(final_assets_dir, out_md.parent).replace("\\", "/")
    mem_path = memory_path or (out_md.parent / "course_memory.json")
    state_path = work_dir / "job_state.json"
    state = json.loads(state_path.read_text(encoding="utf-8")) if state_path.exists() else {"stages": []}

    profile = load_profile(profile_path)
    memory = load_course_memory(mem_path)

    api_key = os.getenv("LLM_API_KEY") or os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("LLM_BASE_URL", "https://api.deepseek.com/v1")
    llm_model = os.getenv("LLM_MODEL", "deepseek-chat")
    vlm_model = os.getenv("VLM_MODEL") or llm_model
    audio_model = os.getenv("AUDIO_MODEL") or vlm_model

    if llm_client is None:
        if not api_key:
            raise RuntimeError(format_actionable_error("Missing LLM_API_KEY."))
        llm_client = OpenAI(api_key=api_key, base_url=base_url)
    if vlm_client is None:
        vlm_client = OpenAI(api_key=os.getenv("VLM_API_KEY") or api_key, base_url=os.getenv("VLM_BASE_URL") or base_url)

    emit("downloading", f"Preparing video {source_url}")
    if local_video and local_video.exists():
        video_path = local_video
        info_path = local_video.with_suffix(".info.json")
        info = json.loads(info_path.read_text(encoding="utf-8")) if info_path.exists() else {}
    else:
        video_path, info = download_video_and_info(source_url, work_dir, cookies_from_browser=cookies_from_browser)
    uploader = str(info.get("uploader") or "")
    duration_sec = int(info.get("duration") or 0)
    state["video_path"] = str(video_path)
    _mark_stage(state, state_path, "downloaded")

    emit("transcribing", "Fetching subtitles or running offline ASR")
    transcript = transcribe_video_resilient(
        source_url,
        video_path,
        work_dir,
        client=vlm_client,
        audio_model=audio_model,
        cookies_from_browser=cookies_from_browser,
    )
    segments = transcript.get("segments", [])
    anchors = extract_spoken_anchors(segments)
    _mark_stage(state, state_path, "transcribed")

    emit("planning", f"Planning outline & visual anchors ({len(segments)} transcript segments)")
    plan = _plan_outline(
        plan_path=work_dir / "stage1_plan.json",
        profile=profile,
        mode=mode,
        memory=memory,
        chapters=info.get("chapters") or [],
        segments=segments,
        anchors=anchors,
        max_keyframes=max_keyframes,
        llm_client=llm_client,
        llm_model=llm_model,
    )
    _mark_stage(state, state_path, "planned")

    emit("verifying_frames", "Extracting sharpness-ranked frames & verifying visuals")
    verified_by_section = _verify_keyframes(
        plan=plan,
        video_path=video_path,
        assets_dir=final_assets_dir,
        domain_targets=profile.get("visual_extraction", {}).get("priority_targets", []),
        max_keyframes=max_keyframes,
        vlm_client=vlm_client,
        vlm_model=vlm_model,
        use_vlm=use_vlm,
    )
    _mark_stage(state, state_path, "frames_verified")

    emit("writing", f"Writing {len(plan.get('sections', []))} structured sections ({mode} mode)")
    draft_md = _write_sections(
        plan=plan,
        profile=profile,
        mode=mode,
        source_url=source_url,
        uploader=uploader,
        duration_sec=duration_sec,
        out_md=out_md,
        assets_prefix=assets_prefix,
        segments=segments,
        verified_by_section=verified_by_section,
        llm_client=llm_client,
        llm_model=llm_model,
    )
    if include_concept_graph:
        emit("concept_graph", "Generating per-note Concept Relationship Graph")
        try:
            graph_sec = generate_concept_graph_section(draft_md, client=llm_client, model=llm_model)
            if graph_sec:
                draft_md = draft_md + "\n\n" + graph_sec
        except Exception:
            pass
    out_md.write_text(draft_md + "\n", encoding="utf-8")
    _mark_stage(state, state_path, "written")

    emit("auditing", "Running automated quality audit & orphan check")
    report = _audit_and_repair(
        out_md=out_md,
        assets_dir=final_assets_dir,
        extra_slop_names=[uploader] if uploader else [],
        llm_client=llm_client,
        llm_model=llm_model,
    )

    update_course_memory(
        mem_path,
        lecture_file=out_md.name,
        lecture_title=plan.get("title_en", out_md.stem),
        motivation=plan.get("one_line_summary_zh", ""),
        new_notations=plan.get("new_notations", {}),
    )
    if mode == "wiki-ingest":
        append_wiki_log(
            out_md.parent / "wiki_log.md",
            note_name=out_md.name,
            title=plan.get("title_en", out_md.stem),
            mode=mode,
            motivation=plan.get("one_line_summary_zh", ""),
        )

    export_report = export_vault(out_md, export_to, export_out or (work_dir / "exports")) if export_to else None
    state["audit"] = report
    _mark_stage(state, state_path, "audited")
    emit("done", f"Saved verified note -> {out_md}")

    return {
        "note": str(out_md),
        "assets_dir": str(final_assets_dir),
        "transcript_source": transcript.get("source"),
        "segments_count": len(segments),
        "audit": report,
        "export": export_report,
    }
