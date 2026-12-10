#!/usr/bin/env python3
"""KnowScribe Unified CLI."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from knowscribe import __version__
from knowscribe.batch import is_playlist_url, run_batch_pipeline, run_course_pipeline
from knowscribe.diagnostics import format_actionable_error, run_doctor
from knowscribe.exporters import (
    SUPPORTED_TARGETS,
    export_to_knowledge_graph,
    export_vault,
    init_obsidian_vault,
    push_note_to_notion,
    push_note_to_siyuan,
)
from knowscribe.exporters.podcast import export_to_podcast
from knowscribe.ingestors.alignment import check_files_alignment
from knowscribe.ingestors.course_crawler import crawl_course_page, save_manifest
from knowscribe.ingestors.media_fetcher import fetch_transcript_resilient, save_transcript
from knowscribe.paper import run_paper_pipeline
from knowscribe.perception.keyframe_extractor import extract_best_frame_at
from knowscribe.perception.slide_processor import extract_pdf_slides
from knowscribe.pipeline import run_standalone_pipeline
from knowscribe.quality.auditor import audit_note
from knowscribe.quality.linter import lint_vault
from knowscribe.synthesis.note_writer import SYNTHESIS_MODES, run_two_stage_synthesis
from knowscribe.synthesis.topic_merger import merge_notes_by_topic
from knowscribe.web import serve_web_studio


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="knowscribe",
        description="Turn video courses and instructional series into structured Markdown notes exportable to Obsidian, Notion, Logseq, SiYuan, Anki & Mindmap.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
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
    p_syn.add_argument("--mode", choices=list(SYNTHESIS_MODES.keys()), default="textbook")

    # 8. export (Multi-App Universal Exporter)
    p_exp = sub.add_parser(
        "export",
        help=f"Export Obsidian notes/vault to other apps ({', '.join(SUPPORTED_TARGETS)}, github, yuque, feishu, all)",
    )
    p_exp.add_argument("source", type=Path, help="Path to a Markdown note or Obsidian Vault folder")
    p_exp.add_argument(
        "--to",
        required=True,
        help="Target app: notion | logseq | siyuan | anki | mindmap | markdown | github | yuque | feishu | all",
    )
    p_exp.add_argument("--out", type=Path, required=True, help="Output directory")

    # 9. sync (Direct API push to Notion or SiYuan Note)
    p_sync = sub.add_parser("sync", help="Push a Markdown note directly to Notion or local SiYuan Note API")
    p_sync.add_argument("--note", type=Path, required=True, help="Path to the Markdown note to push")
    p_sync.add_argument("--to", choices=["notion", "siyuan"], required=True)
    p_sync.add_argument("--notion-parent", type=str, default=None, help="Notion parent page ID (or NOTION_PARENT_PAGE_ID)")
    p_sync.add_argument("--siyuan-notebook", type=str, default=None, help="SiYuan notebook ID (or SIYUAN_NOTEBOOK_ID)")
    p_sync.add_argument("--siyuan-path", type=str, default=None, help="Target document path inside SiYuan notebook")

    # 10. serve (Zero-dependency Local / Docker / Cloud Web Studio)
    p_srv = sub.add_parser("serve", help="Launch KnowScribe Web Studio (Vault browser + 1-click multi-app ZIP export)")
    p_srv.add_argument("--vault", type=Path, default=Path("KnowledgeVault"))
    p_srv.add_argument("--profiles", type=Path, default=Path("profiles"))
    p_srv.add_argument("--host", type=str, default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8765)

    # 11. run (Standalone agent-free end-to-end pipeline — single video OR playlist/collection)
    p_run = sub.add_parser("run", help="Run full agent-free pipeline on a video OR playlist/collection URL")
    p_run.add_argument("url", help="Bilibili / YouTube video or playlist/collection URL")
    p_run.add_argument("--profile", type=Path, required=True, help="Path to YAML domain profile")
    p_run.add_argument("--out", type=Path, required=True, help="Output Markdown file (single video) or folder (playlist)")
    p_run.add_argument("--work-dir", type=Path, default=Path("data/runs/latest"))
    p_run.add_argument("--assets-dir", type=Path, default=None)
    p_run.add_argument("--mode", choices=list(SYNTHESIS_MODES.keys()), default="textbook")
    p_run.add_argument("--max-keyframes", type=int, default=8)
    p_run.add_argument("--playlist", action="store_true", help="Force playlist/collection batch mode")
    p_run.add_argument("--max-videos", type=int, default=12, help="Max episodes in playlist batch mode")
    p_run.add_argument("--force", action="store_true", help="Overwrite existing completed notes in batch mode")
    p_run.add_argument("--no-vlm", action="store_true", help="Skip VLM frame verification (use sharpness only)")
    p_run.add_argument("--no-graph", action="store_true", help="Skip per-note Concept Relationship Graph generation")
    p_run.add_argument("--local-video", type=Path, default=None, help="Reuse already-downloaded local MP4")
    p_run.add_argument("--export", type=str, default=None, help="Optional export target (notion|logseq|siyuan|anki|mindmap|graph|all)")
    p_run.add_argument("--export-out", type=Path, default=None)
    p_run.add_argument("--cookies-from-browser", type=str, default=None)

    # 12. run-course (Official PDF course website end-to-end runner)
    p_rc = sub.add_parser("run-course", help="Crawl an official PDF course website, align transcripts, write all lectures & build Knowledge Graph")
    p_rc.add_argument("url", help="Official course homepage or archive URL containing lecture PDFs")
    p_rc.add_argument("--profile", type=Path, required=True, help="Path to YAML domain profile")
    p_rc.add_argument("--out-dir", type=Path, required=True, help="Output series folder inside KnowledgeVault")
    p_rc.add_argument("--work-dir", type=Path, default=Path("data/runs/course"))
    p_rc.add_argument("--mode", choices=list(SYNTHESIS_MODES.keys()), default="textbook")
    p_rc.add_argument("--max-lectures", type=int, default=10)
    p_rc.add_argument("--html", type=Path, default=None, help="Optional local course HTML snapshot")
    p_rc.add_argument("--force", action="store_true")
    p_rc.add_argument("--export", type=str, default=None)
    p_rc.add_argument("--export-out", type=Path, default=None)
    p_rc.add_argument("--cookies-from-browser", type=str, default=None)

    # 13. audit (Automated quality gate on any note)
    p_aud = sub.add_parser("audit", help="Audit a Markdown note for CJK headings, missing/orphan images, jump links, and slop")
    p_aud.add_argument("note", type=Path)
    p_aud.add_argument("--assets-dir", type=Path, default=None)
    p_aud.add_argument("--prune-orphans", action="store_true")

    # 14. graph (Cross-note Knowledge Relationship Graph: Mermaid + Obsidian .canvas + optional HTML)
    p_grp = sub.add_parser("graph", help="Generate cross-note Knowledge Graph (Mermaid MD + Obsidian .canvas + optional HTML)")
    p_grp.add_argument("source", type=Path, help="Vault or series directory containing Markdown notes")
    p_grp.add_argument("--out-dir", type=Path, default=None, help="Output directory (defaults to source directory)")
    p_grp.add_argument("--canvas-prefix", type=str, default="", help="Vault-relative folder prefix for file-mode Obsidian .canvas")
    p_grp.add_argument("--no-html", action="store_true", help="Write only 00_Knowledge_Graph.md and 00_Knowledge_Graph.canvas (keep vault clean)")

    # 15. doctor (First-run readiness check with 1-line fixes)
    p_doc = sub.add_parser("doctor", help="Check local dependencies, offline ASR cache, and .env API setup")
    p_doc.add_argument("--json", action="store_true", help="Output raw JSON diagnostics")

    # 16. lint (Whole-vault Karpathy LLM-Wiki health check)
    p_lint = sub.add_parser("lint", help="Whole-vault LLM-Wiki linter (broken links, orphan notes/PNGs, merge candidates)")
    p_lint.add_argument("vault", type=Path, help="Vault or series directory to lint")
    p_lint.add_argument("--json", action="store_true", help="Output raw JSON report")

    # 17. merge (Cross-note topic deduplication & comparison compiler)
    p_mrg = sub.add_parser("merge", help="Merge & deduplicate multiple related notes into one Topic-Mastery Handbook")
    p_mrg.add_argument("sources", nargs="+", type=Path, help="2+ Markdown notes or a folder of notes")
    p_mrg.add_argument("--out", type=Path, required=True, help="Output merged Markdown handbook path")
    p_mrg.add_argument("--title", type=str, default=None, help="Optional English handbook title")
    p_mrg.add_argument("--profile", type=Path, default=None, help="Optional YAML domain profile")
    p_mrg.add_argument("--into-existing", action="store_true", help="Incrementally merge new notes into an existing --out handbook")
    p_mrg.add_argument("--no-graph", action="store_true", help="Skip concept relationship graph section")

    # 18. podcast (Dual-host active-review podcast script & MP3 synthesizer)
    p_pod = sub.add_parser("podcast", help="Generate a NotebookLM-style dual-host review script & MP3 audio from notes")
    p_pod.add_argument("source", type=Path, help="Markdown note or series directory")
    p_pod.add_argument("--out-dir", type=Path, required=True, help="Output directory for script & MP3")
    p_pod.add_argument("--lang", choices=["zh", "en"], default="zh")
    p_pod.add_argument("--minutes", type=int, default=5, help="Target review duration in minutes")
    p_pod.add_argument(
        "--provider",
        choices=["auto", "minimax", "siliconflow", "openai", "edge", "kokoro", "say"],
        default="auto",
        help="TTS backend priority (default: auto -> MiniMax -> SiliconFlow/OpenAI -> edge-tts -> Kokoro -> say)",
    )
    p_pod.add_argument("--script-only", action="store_true", help="Generate script (.md + .json) without TTS MP3 synthesis")

    # 19. run-paper (ArXiv PDF + Explainer Video joint compiler)
    p_pap = sub.add_parser("run-paper", help="Fuse an ArXiv/local PDF paper with an optional explainer video into one mastery note")
    p_pap.add_argument("paper", help="ArXiv URL/ID (e.g. 2410.24164) or placeholder when passing --pdf")
    p_pap.add_argument("--video", type=str, default=None, help="Optional YouTube or Bilibili explainer video URL")
    p_pap.add_argument("--pdf", type=Path, default=None, help="Optional local paper PDF file")
    p_pap.add_argument("--out", type=Path, required=True, help="Output Markdown note path")
    p_pap.add_argument("--work-dir", type=Path, default=Path("data/runs/paper"))
    p_pap.add_argument("--profile", type=Path, default=None)
    p_pap.add_argument("--max-pages", type=int, default=18)
    p_pap.add_argument("--no-graph", action="store_true")
    p_pap.add_argument("--cookies-from-browser", type=str, default=None)
    return parser


def _print_progress(stage: str, msg: str) -> None:
    print(f"[{stage}] {msg}", file=sys.stderr, flush=True)


def _handle_run(args: argparse.Namespace) -> None:
    batch_mode = args.playlist or (args.out.suffix.lower() != ".md" and is_playlist_url(args.url))
    if batch_mode:
        out_dir = args.out if args.out.suffix.lower() != ".md" else args.out.parent
        res = run_batch_pipeline(
            args.url,
            profile_path=args.profile,
            out_dir=out_dir,
            work_dir=args.work_dir,
            mode=args.mode,
            max_videos=args.max_videos,
            use_vlm=not args.no_vlm,
            max_keyframes=args.max_keyframes,
            include_concept_graph=not args.no_graph,
            export_to=args.export,
            export_out=args.export_out,
            cookies_from_browser=args.cookies_from_browser,
            force=args.force,
            progress_cb=_print_progress,
        )
    else:
        res = run_standalone_pipeline(
            source_url=args.url,
            profile_path=args.profile,
            out_md=args.out,
            work_dir=args.work_dir,
            assets_dir=args.assets_dir,
            mode=args.mode,
            use_vlm=not args.no_vlm,
            max_keyframes=args.max_keyframes,
            include_concept_graph=not args.no_graph,
            export_to=args.export,
            export_out=args.export_out,
            cookies_from_browser=args.cookies_from_browser,
            local_video=args.local_video,
            progress_cb=_print_progress,
        )
    print(json.dumps(res, indent=2, ensure_ascii=False))


def _handle_doctor(args: argparse.Namespace) -> None:
    rep = run_doctor()
    if args.json:
        print(json.dumps(rep, indent=2, ensure_ascii=False))
    else:
        print(f"KnowScribe {__version__} Doctor — {'READY' if rep['ready'] else 'ACTION NEEDED'}")
        for chk in rep["checks"]:
            tag = "OK" if chk["ok"] else ("OPT" if chk.get("optional") else "FAIL")
            print(f"  [{tag:4s}] {chk['name']:12s}: {chk['detail']}")
            if chk.get("fix"):
                print(f"         -> {chk['fix']}")
    if not rep["ready"]:
        raise SystemExit(1)


def _dispatch(args: argparse.Namespace) -> None:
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
        report = check_files_alignment(args.slides_json, args.transcript_json, slides_source_hint=args.slides_hint)
        print(json.dumps(report, indent=2, ensure_ascii=False))
    elif args.command == "synthesize":
        run_two_stage_synthesis(
            profile_path=args.profile,
            slides_json=args.slides_json,
            transcript_json=args.transcript_json,
            out_md=args.out,
            memory_path=args.memory,
            assets_prefix=args.assets_prefix,
            mode=args.mode,
        )
        print(f"Generated study note ({args.mode} mode) -> {args.out}")
    elif args.command == "export":
        print(json.dumps(export_vault(args.source, args.to, args.out), indent=2, ensure_ascii=False))
    elif args.command == "sync":
        if args.to == "notion":
            res = push_note_to_notion(args.note, parent_page_id=args.notion_parent)
        else:
            res = push_note_to_siyuan(args.note, notebook_id=args.siyuan_notebook, doc_path=args.siyuan_path)
        print(json.dumps(res, indent=2, ensure_ascii=False))
    elif args.command == "serve":
        serve_web_studio(args.vault, args.profiles, host=args.host, port=args.port)
    elif args.command == "run":
        _handle_run(args)
    elif args.command == "run-course":
        res = run_course_pipeline(
            args.url,
            profile_path=args.profile,
            out_dir=args.out_dir,
            work_dir=args.work_dir,
            mode=args.mode,
            max_lectures=args.max_lectures,
            html_path=args.html,
            cookies_from_browser=args.cookies_from_browser,
            export_to=args.export,
            export_out=args.export_out,
            force=args.force,
            progress_cb=_print_progress,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
    elif args.command == "audit":
        res = audit_note(args.note, assets_dir=args.assets_dir, prune_orphans=args.prune_orphans)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        if not res["passed"]:
            raise SystemExit(1)
    elif args.command == "graph":
        out_dir = args.out_dir or (args.source.parent if args.source.is_file() else args.source)
        res = export_to_knowledge_graph(
            args.source,
            out_dir,
            write_html=not args.no_html,
            canvas_path_prefix=args.canvas_prefix,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
    elif args.command == "doctor":
        _handle_doctor(args)
    elif args.command == "lint":
        rep = lint_vault(args.vault)
        if args.json:
            print(json.dumps(rep, indent=2, ensure_ascii=False))
        else:
            status = "PASS" if rep["passed"] else f"FAIL ({rep['hard_error_count']} hard errors)"
            print(f"KnowScribe Lint — {status} ({rep['notes_scanned']} notes, {rep['pngs_scanned']} PNGs)")
            for key, label in (
                ("cjk_headings", "CJK headings"),
                ("missing_embeds", "Missing images"),
                ("orphan_pngs", "Orphan PNGs"),
                ("broken_wikilinks", "Broken wikilinks"),
                ("slop_hits", "Style slop warnings"),
                ("orphan_notes", "Unlinked notes"),
            ):
                if rep[key]:
                    print(f"  [{label}: {len(rep[key])}]")
                    for item in rep[key][:10]:
                        print(f"    - {item}")
            if rep["merge_candidates"]:
                print(f"  [Merge candidates: {len(rep['merge_candidates'])} shared H2 sections]")
        if not rep["passed"]:
            raise SystemExit(1)
    elif args.command == "merge":
        res = merge_notes_by_topic(
            args.sources,
            out_md=args.out,
            topic_title=args.title,
            profile_path=args.profile,
            into_existing=args.into_existing,
            include_concept_graph=not args.no_graph,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
    elif args.command == "podcast":
        res = export_to_podcast(
            args.source,
            args.out_dir,
            language=args.lang,
            duration_min=args.minutes,
            script_only=args.script_only,
            provider=args.provider,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))
    elif args.command == "run-paper":
        res = run_paper_pipeline(
            args.paper,
            out_md=args.out,
            work_dir=args.work_dir,
            video_url=args.video,
            local_pdf=args.pdf,
            profile_path=args.profile,
            max_pages=args.max_pages,
            include_concept_graph=not args.no_graph,
            cookies_from_browser=args.cookies_from_browser,
            progress_cb=_print_progress,
        )
        print(json.dumps(res, indent=2, ensure_ascii=False))


def main() -> None:
    args = build_parser().parse_args()
    try:
        _dispatch(args)
    except SystemExit:
        raise
    except Exception as exc:
        print(format_actionable_error(exc), file=sys.stderr)
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
