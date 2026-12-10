"""Batch playlist/collection runner and official PDF course orchestrator (`knowscribe run-course`)."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse

import requests

from knowscribe.diagnostics import format_actionable_error
from knowscribe.exporters import export_to_knowledge_graph, export_vault
from knowscribe.ingestors.alignment import check_files_alignment
from knowscribe.ingestors.course_crawler import crawl_course_page, save_manifest
from knowscribe.ingestors.media_fetcher import fetch_transcript_resilient, save_transcript
from knowscribe.perception.slide_processor import extract_pdf_slides
from knowscribe.pipeline import run_standalone_pipeline
from knowscribe.quality.auditor import audit_note
from knowscribe.synthesis.note_writer import run_two_stage_synthesis
from knowscribe.utils import load_dotenv_file

ProgressCallback = Callable[[str, str], None]


def is_playlist_url(url: str) -> bool:
    """Detect whether a URL points to a YouTube/Bilibili playlist, collection, or channel list."""
    low = url.lower()
    if "youtube.com/playlist" in low:
        return True
    if ("youtube.com/watch" in low or "youtu.be/" in low) and "list=" in low and "index=" not in low:
        return "playlist" in low
    if any(
        token in low
        for token in (
            "space.bilibili.com/",
            "collectiondetail",
            "seriesdetail",
            "/lists/",
            "/medialist/",
            "/channel/",
            "/videos",
        )
    ):
        return True
    return False


def _slugify(title: str, fallback: str) -> str:
    clean = re.sub(r"[^A-Za-z0-9]+", "_", title).strip("_")
    if len(clean) < 3:
        clean = fallback
    return clean[:48]


def enumerate_playlist_videos(
    playlist_url: str,
    *,
    max_videos: int = 20,
    cookies_from_browser: str | None = None,
) -> list[dict[str, str]]:
    """Enumerate video URLs and titles from a playlist/collection via yt-dlp --flat-playlist."""
    cmd = [
        sys.executable,
        "-m",
        "yt_dlp",
        "--flat-playlist",
        "-J",
        "--playlist-end",
        str(max(1, max_videos)),
    ]
    if cookies_from_browser:
        cmd.extend(["--cookies-from-browser", cookies_from_browser])
    cmd.append(playlist_url)
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0 or not res.stdout.strip():
        raise RuntimeError(format_actionable_error(f"Playlist enumeration failed: {(res.stderr or res.stdout)[-400:]}"))

    data = json.loads(res.stdout)
    entries = data.get("entries") or [data]
    videos: list[dict[str, str]] = []
    for idx, entry in enumerate(entries, 1):
        if not isinstance(entry, dict):
            continue
        vid_url = entry.get("webpage_url") or entry.get("url") or ""
        vid_id = str(entry.get("id") or f"ep{idx:02d}")
        if vid_url and not vid_url.startswith("http"):
            if "bilibili" in playlist_url.lower() or vid_id.startswith("BV"):
                vid_url = f"https://www.bilibili.com/video/{vid_id}/"
            else:
                vid_url = f"https://www.youtube.com/watch?v={vid_id}"
        if not vid_url:
            continue
        videos.append({"id": vid_id, "title": str(entry.get("title") or vid_id), "url": vid_url})
        if len(videos) >= max_videos:
            break
    return videos


def _write_series_overview(
    out_dir: Path,
    *,
    series_title: str,
    source_url: str,
    profile_id: str,
    notes: list[dict[str, Any]],
) -> Path:
    overview = out_dir / "00_Series_Overview.md"
    rows = [
        f"| {idx:02d} | [[{Path(n['note']).stem}\\|{n.get('title') or Path(n['note']).stem}]] | {n.get('status', 'done')} |"
        for idx, n in enumerate(notes, 1)
    ]
    content = (
        f"---\n"
        f"title: \"{series_title} — Series Overview\"\n"
        f"source: \"{source_url}\"\n"
        f"profile: \"{profile_id}\"\n"
        f"tags:\n"
        f"  - knowscribe\n"
        f"  - index\n"
        f"  - moc\n"
        f"---\n\n"
        f"# {series_title}\n\n"
        f"Source: [{source_url}]({source_url}) · Knowledge Graph: [[00_Knowledge_Graph|Mermaid Graph]] · [[00_Knowledge_Graph.canvas|Obsidian Canvas]]\n\n"
        f"## Episodes ({len(notes)})\n\n"
        f"| # | Note | Status |\n"
        f"| :---: | :--- | :---: |\n"
        + "\n".join(rows)
        + "\n"
    )
    overview.write_text(content, encoding="utf-8")
    return overview


def run_batch_pipeline(
    playlist_url: str,
    *,
    profile_path: Path,
    out_dir: Path,
    work_dir: Path,
    mode: str = "textbook",
    max_videos: int = 12,
    use_vlm: bool = True,
    max_keyframes: int = 8,
    include_concept_graph: bool = True,
    export_to: str | None = None,
    export_out: Path | None = None,
    cookies_from_browser: str | None = None,
    force: bool = False,
    video_entries: list[dict[str, str]] | None = None,
    progress_cb: ProgressCallback | None = None,
) -> dict[str, Any]:
    """Run KnowScribe across a playlist/collection, then build overview + knowledge graph."""
    load_dotenv_file()
    emit = progress_cb or (lambda _stage, _msg: None)
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    emit("enumerating", f"Discovering videos in {playlist_url}")
    entries = video_entries if video_entries is not None else enumerate_playlist_videos(
        playlist_url,
        max_videos=max_videos,
        cookies_from_browser=cookies_from_browser,
    )
    if not entries:
        raise RuntimeError(f"No videos discovered from {playlist_url}")

    results: list[dict[str, Any]] = []
    for idx, entry in enumerate(entries[:max_videos], 1):
        slug = _slugify(entry.get("title", ""), f"ep{idx:02d}")
        note_path = out_dir / f"{idx:02d}_{slug}.md"
        ep_work = work_dir / f"ep{idx:02d}_{entry.get('id', slug)}"
        emit("episode", f"[{idx}/{len(entries[:max_videos])}] {entry.get('title', entry['url'])}")

        if note_path.is_file() and note_path.stat().st_size > 200 and not force:
            results.append({"note": str(note_path), "title": entry.get("title", note_path.stem), "status": "resumed"})
            continue

        res = run_standalone_pipeline(
            source_url=entry["url"],
            profile_path=profile_path,
            out_md=note_path,
            work_dir=ep_work,
            mode=mode,
            use_vlm=use_vlm,
            max_keyframes=max_keyframes,
            include_concept_graph=include_concept_graph,
            cookies_from_browser=cookies_from_browser,
            progress_cb=lambda st, detail, i=idx, tot=len(entries[:max_videos]): emit(st, f"[{i}/{tot}] {detail}"),
        )
        results.append({"note": res["note"], "title": entry.get("title", note_path.stem), "status": "done", "audit": res["audit"]})

    emit("graph", "Generating series overview and Knowledge Graph + Obsidian Canvas")
    overview = _write_series_overview(
        out_dir,
        series_title=out_dir.name.replace("-", " ").replace("_", " "),
        source_url=playlist_url,
        profile_id=profile_path.stem,
        notes=results,
    )
    graph_report = export_to_knowledge_graph(out_dir, out_dir, write_html=False)

    export_report = None
    if export_to:
        emit("export", f"Exporting series to {export_to}")
        export_report = export_vault(out_dir, export_to, export_out or (work_dir / "exports"))

    emit("done", f"Completed {len(results)} notes in {out_dir}")
    return {
        "mode": "batch_playlist",
        "out_dir": str(out_dir),
        "overview": str(overview),
        "graph": graph_report,
        "notes_count": len(results),
        "notes": results,
        "export": export_report,
    }


def _download_pdf(url: str, dest: Path) -> Path:
    if dest.is_file() and dest.stat().st_size > 1000:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    resp = requests.get(url, timeout=45, headers={"User-Agent": "KnowScribe/0.6"})
    resp.raise_for_status()
    dest.write_bytes(resp.content)
    return dest


def run_course_pipeline(
    course_url: str,
    *,
    profile_path: Path,
    out_dir: Path,
    work_dir: Path,
    mode: str = "textbook",
    max_lectures: int = 10,
    html_path: Path | None = None,
    cookies_from_browser: str | None = None,
    export_to: str | None = None,
    export_out: Path | None = None,
    force: bool = False,
    progress_cb: ProgressCallback | None = None,
) -> dict[str, Any]:
    """One-command Path A orchestrator: crawl official PDF slides -> extract -> align -> synthesize -> graph."""
    load_dotenv_file()
    emit = progress_cb or (lambda _stage, _msg: None)
    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    emit("crawling", f"Crawling official course materials at {course_url}")
    manifest = crawl_course_page(course_url, html_path=html_path)
    manifest_path = work_dir / "manifest.json"
    save_manifest(manifest, manifest_path)

    slides_list = manifest.get("slides", [])[:max_lectures]
    videos_list = manifest.get("videos", [])
    if not slides_list:
        raise RuntimeError(
            f"No PDF slides discovered at {course_url}.\n"
            "Fix: pass a direct video/playlist URL to `knowscribe run`, or pass a saved page with `--html page.html`."
        )

    mem_path = out_dir / "course_memory.json"
    notes: list[dict[str, Any]] = []

    for idx, slide_item in enumerate(slides_list, 1):
        slide_url = slide_item["url"]
        slide_title = slide_item.get("label") or Path(urlparse(slide_url).path).stem or f"Lecture {idx}"
        slug = _slugify(slide_title, f"Lecture_{idx:02d}")
        note_path = out_dir / f"{idx:02d}_{slug}.md"
        lec_assets = out_dir / "assets" / f"lec{idx:02d}"
        lec_work = work_dir / f"lec{idx:02d}"

        emit("lecture", f"[{idx}/{len(slides_list)}] {slide_title}")
        if note_path.is_file() and note_path.stat().st_size > 200 and not force:
            notes.append({"note": str(note_path), "title": slide_title, "status": "resumed"})
            continue

        pdf_path = _download_pdf(slide_url, lec_work / f"lec_{idx:02d}.pdf")
        slides_json = lec_work / "slides.json"
        extract_pdf_slides(pdf_path, slides_json, render_dir=lec_assets)

        transcript_json: Path | None = None
        alignment_report: dict[str, Any] | None = None
        if idx - 1 < len(videos_list):
            vid_url = videos_list[idx - 1]["url"]
            emit("transcript", f"[{idx}/{len(slides_list)}] Fetching transcript for {vid_url}")
            tr = fetch_transcript_resilient(
                vid_url,
                lec_work / "audio",
                cookies_from_browser=cookies_from_browser,
                allow_audio_fallback=False,
            )
            if tr.get("segments"):
                transcript_json = lec_work / "transcript.json"
                save_transcript(tr, transcript_json)
                alignment_report = check_files_alignment(slides_json, transcript_json, slides_source_hint=slide_url)

        emit("writing", f"[{idx}/{len(slides_list)}] Synthesizing {note_path.name}")
        run_two_stage_synthesis(
            profile_path=profile_path,
            slides_json=slides_json,
            transcript_json=transcript_json,
            out_md=note_path,
            memory_path=mem_path,
            assets_prefix=f"assets/lec{idx:02d}",
            mode=mode,
        )
        audit_report = audit_note(
            note_path,
            assets_dir=lec_assets,
            require_timestamp_links=False,
            prune_orphans=True,
        )
        notes.append({
            "note": str(note_path),
            "title": slide_title,
            "status": "done",
            "alignment": alignment_report,
            "audit": audit_report,
        })

    emit("graph", "Generating course overview and Knowledge Graph + Obsidian Canvas")
    course_title = manifest.get("course_title") or out_dir.name.replace("-", " ").replace("_", " ")
    overview = _write_series_overview(
        out_dir,
        series_title=course_title,
        source_url=course_url,
        profile_id=profile_path.stem,
        notes=notes,
    )
    graph_report = export_to_knowledge_graph(out_dir, out_dir, write_html=False)

    export_report = None
    if export_to:
        emit("export", f"Exporting course to {export_to}")
        export_report = export_vault(out_dir, export_to, export_out or (work_dir / "exports"))

    emit("done", f"Completed {len(notes)} lectures in {out_dir}")
    return {
        "mode": "official_course",
        "course_title": course_title,
        "manifest": str(manifest_path),
        "out_dir": str(out_dir),
        "overview": str(overview),
        "graph": graph_report,
        "notes_count": len(notes),
        "notes": notes,
        "export": export_report,
    }
