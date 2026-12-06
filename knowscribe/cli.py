#!/usr/bin/env python3
"""KnowScribe Unified CLI."""

from __future__ import annotations

import argparse
from pathlib import Path

from knowscribe.exporters.obsidian import init_obsidian_vault
from knowscribe.ingestors.alignment import check_files_alignment
from knowscribe.ingestors.course_crawler import crawl_course_page, save_manifest
from knowscribe.ingestors.media_fetcher import fetch_transcript_resilient, save_transcript
from knowscribe.perception.keyframe_extractor import extract_best_frame_at
from knowscribe.perception.slide_processor import extract_pdf_slides
from knowscribe.synthesis.note_writer import run_two_stage_synthesis


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="knowscribe",
        description="KnowScribe: Anti-AI-slop, multimodal Course-to-Textbook engine for Obsidian.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. init-vault
    p_init = sub.add_parser("init-vault", help="Initialize an Obsidian Vault directory")
    p_init.add_argument("--vault", type=Path, required=True)

    # 2. crawl
    p_crawl = sub.add_parser("crawl", help="Discover official course slides, handouts, and videos")
    p_crawl.add_argument("--url", required=True)
    p_crawl.add_argument("--out", type=Path, required=True)
    p_crawl.add_argument("--html", type=Path, default=None)

    # 3. extract-slides
    p_slides = sub.add_parser("extract-slides", help="Extract PDF slide text and render PNG pages")
    p_slides.add_argument("--pdf", type=Path, required=True)
    p_slides.add_argument("--out-json", type=Path, required=True)
    p_slides.add_argument("--render-dir", type=Path, default=None)
    p_slides.add_argument("--scale", type=float, default=1.8)

    # 4. fetch-transcript
    p_tr = sub.add_parser("fetch-transcript", help="3-tier resilient transcript & audio-fallback fetcher")
    p_tr.add_argument("--url", required=True)
    p_tr.add_argument("--work-dir", type=Path, required=True)
    p_tr.add_argument("--out-json", type=Path, required=True)
    p_tr.add_argument("--cookies-from-browser", type=str, default=None)
    p_tr.add_argument("--no-audio-fallback", action="store_true")

    # 5. keyframe
    p_kf = sub.add_parser("keyframe", help="Extract sharpest video frame around a semantic timestamp")
    p_kf.add_argument("--video", type=Path, required=True)
    p_kf.add_argument("--timestamp", type=float, required=True, help="Target time in seconds")
    p_kf.add_argument("--out", type=Path, required=True)
    p_kf.add_argument("--window", type=float, default=2.0)

    # 6. verify-alignment
    p_align = sub.add_parser("verify-alignment", help="Check term & content alignment between slides and video")
    p_align.add_argument("--slides-json", type=Path, required=True)
    p_align.add_argument("--transcript-json", type=Path, required=True)
    p_align.add_argument("--slides-hint", type=str, default="")

    # 7. synthesize
    p_syn = sub.add_parser("synthesize", help="Run two-stage human-flow deep note synthesis")
    p_syn.add_argument("--profile", type=Path, required=True)
    p_syn.add_argument("--slides-json", type=Path, default=None)
    p_syn.add_argument("--transcript-json", type=Path, default=None)
    p_syn.add_argument("--out", type=Path, required=True)
    p_syn.add_argument("--memory", type=Path, required=True)
    p_syn.add_argument("--assets-prefix", type=str, default="assets")

    args = parser.parse_args()

    if args.command == "init-vault":
        init_obsidian_vault(args.vault)
        print(f"Initialized Obsidian Vault at {args.vault}")
    elif args.command == "crawl":
        manifest = crawl_course_page(args.url, html_path=args.html)
        save_manifest(manifest, args.out)
        print(f"Saved manifest ({len(manifest['slides'])} slides, {len(manifest['videos'])} videos) -> {args.out}")
    elif args.command == "extract-slides":
        slides = extract_pdf_slides(args.pdf, args.out_json, render_dir=args.render_dir, scale=args.scale)
        print(f"Extracted {len(slides)} slides -> {args.out_json}")
    elif args.command == "fetch-transcript":
        res = fetch_transcript_resilient(
            args.url,
            args.work_dir,
            cookies_from_browser=args.cookies_from_browser,
            allow_audio_fallback=not args.no_audio_fallback,
        )
        save_transcript(res, args.out_json)
        print(f"Transcript fetched via {res['source']} ({len(res['segments'])} segments) -> {args.out_json}")
    elif args.command == "keyframe":
        extract_best_frame_at(args.video, args.timestamp, args.out, window_sec=args.window)
        print(f"Saved sharpest keyframe -> {args.out}")
    elif args.command == "verify-alignment":
        import json as _json
        report = check_files_alignment(args.slides_json, args.transcript_json, slides_source_hint=args.slides_hint)
        print(_json.dumps(report, indent=2, ensure_ascii=False))
    elif args.command == "synthesize":
        run_two_stage_synthesis(
            profile_path=args.profile,
            slides_json=args.slides_json,
            transcript_json=args.transcript_json,
            out_md=args.out,
            memory_path=args.memory,
            assets_prefix=args.assets_prefix,
        )
        print(f"Generated study note -> {args.out}")


if __name__ == "__main__":
    main()
