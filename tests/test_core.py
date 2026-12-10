"""Core unit tests for KnowScribe (pipeline + multi-app exporters)."""

from __future__ import annotations

import io
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import yaml
from PIL import Image

from knowscribe.batch import is_playlist_url, run_batch_pipeline, run_course_pipeline
from knowscribe.diagnostics import format_actionable_error, run_doctor
from knowscribe.exporters import SUPPORTED_TARGETS, export_vault, init_obsidian_vault
from knowscribe.exporters.graph import build_knowledge_graph, render_graph_html, render_obsidian_canvas
from knowscribe.exporters.notion import markdown_to_notion_blocks
from knowscribe.exporters.podcast import _render_minimax_tts_clips, _resolve_openai_tts_voices, export_to_podcast
from knowscribe.ingestors.alignment import check_material_video_alignment
from knowscribe.ingestors.course_crawler import crawl_course_page
from knowscribe.ingestors.local_asr import get_sensevoice_candidate_urls
from knowscribe.ingestors.media_fetcher import extract_youtube_id, format_timestamp
from knowscribe.paper import extract_arxiv_id, run_paper_pipeline
from knowscribe.pipeline import build_video_jump_url, generate_concept_graph_section, run_standalone_pipeline
from knowscribe.quality.auditor import audit_note
from knowscribe.quality.linter import lint_vault
from knowscribe.synthesis.course_memory import load_course_memory, update_course_memory
from knowscribe.synthesis.insight_miner import extract_spoken_anchors
from knowscribe.synthesis.note_writer import SYNTHESIS_MODES, append_wiki_log
from knowscribe.synthesis.topic_merger import merge_notes_by_topic
from knowscribe.web import JobManager, _safe_resolve, build_export_zip_bytes, build_quiz_cards, build_vault_summary

ROOT = Path(__file__).resolve().parent.parent


class TestKnowScribeCore(unittest.TestCase):
    def test_all_domain_profiles_valid(self) -> None:
        profiles = sorted((ROOT / "profiles").glob("*.yaml"))
        self.assertGreaterEqual(len(profiles), 12)
        for p in profiles:
            data = yaml.safe_load(p.read_text(encoding="utf-8"))
            self.assertIn("id", data)
            self.assertIn("visual_extraction", data)
            self.assertIn("writing_rules", data)

    def test_youtube_id_and_timestamp(self) -> None:
        self.assertEqual(extract_youtube_id("https://www.youtube.com/watch?v=GKoKNYaBvM0&list=abc"), "GKoKNYaBvM0")
        self.assertEqual(extract_youtube_id("https://youtu.be/SupFHGbytvA"), "SupFHGbytvA")
        self.assertEqual(format_timestamp(3665), "01:01:05")

    def test_spoken_insight_miner(self) -> None:
        segs = [
            {"start": "00:00:01", "text": "Welcome everyone to today's class."},
            {"start": "00:01:10", "text": "The subtle pitfall here is that the distribution shifts over time."},
            {"start": "00:01:15", "text": "So error accumulates quadratically instead of linearly."},
        ]
        anchors = extract_spoken_anchors(segs, context_window=1)
        self.assertEqual(len(anchors), 1)
        self.assertIn("pitfall", anchors[0]["excerpt"])

    def test_course_crawler_html(self) -> None:
        html = """
        <html><head><title>Demo RL Course</title></head><body>
          <ul>
            <li>Lecture 1: Intro <a href="/slides/lec-1.pdf">Slides</a></li>
            <li><a href="/hw/hw1.pdf">Homework 1</a></li>
            <li><a href="https://www.youtube.com/watch?v=SupFHGbytvA">Video</a></li>
          </ul>
        </body></html>
        """
        with tempfile.TemporaryDirectory() as td:
            hp = Path(td) / "index.html"
            hp.write_text(html, encoding="utf-8")
            m = crawl_course_page("https://example.edu/rl/", html_path=hp)
            self.assertEqual(len(m["slides"]), 1)
            self.assertEqual(len(m["homeworks"]), 1)
            self.assertEqual(len(m["videos"]), 1)

    def test_material_video_alignment_detects_term_mismatch(self) -> None:
        bad = check_material_video_alignment(
            slides_text="Flow matching action chunking diffusion policy pre-training",
            slides_source_hint="deeprlcourse-sp26/lec-3.pdf",
            video_title="CS 285 (Fall 2023): Lecture 3",
            transcript_text="Today we cover imitation learning basics and behavioral cloning.",
        )
        self.assertFalse(bad["term_match"])
        self.assertFalse(bad["aligned"])
        self.assertTrue(any("TERM MISMATCH" in w for w in bad["warnings"]))

        good = check_material_video_alignment(
            slides_text="Flow matching action chunking diffusion policy pre-training",
            slides_source_hint="deeprlcourse-sp26/lec-3.pdf",
            video_title="CS 185/285 (Spring 2026): Lecture 3, Supervised Learning of Behaviors",
            transcript_text="In flow matching and diffusion policy, action chunking with pre-training works remarkably well.",
        )
        self.assertTrue(good["term_match"])
        self.assertTrue(good["aligned"])

    def test_course_memory_and_obsidian_init(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            vault = init_obsidian_vault(Path(td) / "Vault")
            self.assertTrue((vault / ".obsidian" / "app.json").exists())
            mem_path = vault / "AI-Embodied-Intelligence" / "course_memory.json"
            update_course_memory(
                mem_path,
                lecture_file="01_Intro.md",
                lecture_title="Lecture 1: Intro",
                motivation="Frame decision making.",
                new_notations={"pi": "policy"},
            )
            mem = load_course_memory(mem_path)
            self.assertEqual(mem["notation_table"]["pi"], "policy")
            self.assertEqual(len(mem["completed_lectures"]), 1)

    def test_multi_app_exporters_all_targets(self) -> None:
        sample_md = """---
title: "Sample Biomechanics Note"
coach: "Demo Coach"
tags:
  - fitness
  - biomechanics
---

# Sample Biomechanics Note

See also [[00_Overview|Overview]] and formula $\\tau = F \\cdot d_\\perp$.

> [!tip] Key Principle
> Keep scapular plane alignment around 30 degrees.

## Vertical Pulling Mechanics

### Wide-Grip Inverse Depth Rule

Wider grip requires shallower pull depth to avoid anterior humeral glide and upper-trap compensation.

| ❌ Over-Pulling to Chest | ✅ Chin-Level Stop |
| :---: | :---: |
| ![[assets/demo/wrong.png\\|260]] | ![[assets/demo/right.png\\|260]] |
| [▶ 03:02](https://www.bilibili.com/video/BV14QKF6FEkP/?t=182) Wrong form | [▶ 06:22](https://www.bilibili.com/video/BV14QKF6FEkP/?t=382) Right form |
"""
        with tempfile.TemporaryDirectory() as td:
            src_dir = Path(td) / "VaultSample"
            img_dir = src_dir / "assets" / "demo"
            img_dir.mkdir(parents=True)
            (img_dir / "wrong.png").write_bytes(b"\x89PNG\r\n\x1a\nfake")
            (img_dir / "right.png").write_bytes(b"\x89PNG\r\n\x1a\nfake")
            (src_dir / "01_Sample.md").write_text(sample_md, encoding="utf-8")

            out_root = Path(td) / "exports"
            summary = export_vault(src_dir, "all", out_root)
            self.assertEqual(set(summary["results"].keys()), set(SUPPORTED_TARGETS))

            # 1. Standard Markdown (Yuque / Feishu / Typora)
            md_text = (out_root / "markdown" / "01_Sample.md").read_text(encoding="utf-8")
            self.assertNotIn("![[", md_text)
            self.assertIn("![wrong](assets/demo/wrong.png)", md_text)
            self.assertIn("[Overview](00_Overview.md)", md_text)
            self.assertIn("?t=182", md_text)
            self.assertTrue((out_root / "markdown" / "assets" / "demo" / "wrong.png").exists())

            # 2. Notion offline bundle + API block conversion
            notion_text = (out_root / "notion" / "01_Sample.md").read_text(encoding="utf-8")
            self.assertIn("`#fitness`", notion_text)
            self.assertIn("![](", notion_text.replace("![wrong](", "![]("))
            blocks = markdown_to_notion_blocks(sample_md)
            self.assertTrue(any(b["type"] == "heading_2" for b in blocks))

            # 3. Logseq graph
            logseq_page = (out_root / "logseq" / "pages" / "01_Sample.md").read_text(encoding="utf-8")
            self.assertIn("title:: Sample Biomechanics Note", logseq_page)
            self.assertIn("![](../assets/demo_wrong.png)", logseq_page.replace("![wrong](", "![]("))
            self.assertTrue((out_root / "logseq" / "assets" / "demo_wrong.png").exists())

            # 4. SiYuan package
            self.assertTrue((out_root / "siyuan" / "01_Sample.md").exists())
            self.assertTrue((out_root / "siyuan" / "assets" / "demo" / "right.png").exists())

            # 5. Anki TSV deck
            anki_deck = Path(summary["results"]["anki"]["deck_file"]).read_text(encoding="utf-8")
            self.assertIn("#separator:tab", anki_deck)
            self.assertGreaterEqual(summary["results"]["anki"]["cards_generated"], 2)

            # 6. Mindmap (Markdown + HTML)
            mm_md = Path(summary["results"]["mindmap"]["markdown_file"])
            mm_html = Path(summary["results"]["mindmap"]["html_file"])
            self.assertTrue(mm_md.exists() and mm_html.exists())
            self.assertIn("Wide-Grip Inverse Depth Rule", mm_md.read_text(encoding="utf-8"))
            self.assertIn("markmap-autoloader", mm_html.read_text(encoding="utf-8"))

            # 7. Knowledge Graph (Mermaid MD + Obsidian Canvas + Interactive HTML)
            g_res = summary["results"]["graph"]
            self.assertTrue(Path(g_res["markdown_file"]).exists())
            self.assertTrue(Path(g_res["canvas_file"]).exists())
            self.assertTrue(Path(g_res["html_file"]).exists())

    def test_github_html_width_export_and_agent_skill_present(self) -> None:
        self.assertTrue((ROOT / "skills" / "knowscribe" / "SKILL.md").exists())
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "n.md"
            (Path(td) / "assets").mkdir()
            (Path(td) / "assets" / "a.png").write_bytes(b"\x89PNG\r\n\x1a\n")
            src.write_text("# T\n\n![[assets/a.png|260]]\n", encoding="utf-8")
            out = Path(td) / "gh"
            export_vault(src, "github", out)
            txt = (out / "n.md").read_text(encoding="utf-8")
            self.assertIn('<img src="assets/a.png" alt="a" width="260" />', txt)

    def test_synthesis_modes_and_wiki_log(self) -> None:
        self.assertEqual(set(SYNTHESIS_MODES.keys()), {"textbook", "wisdom", "wiki-ingest", "feynman"})
        with tempfile.TemporaryDirectory() as td:
            log = Path(td) / "wiki_log.md"
            append_wiki_log(log, note_name="01_Test.md", title="Test Note", mode="wiki-ingest", motivation="Added core delta")
            content = log.read_text(encoding="utf-8")
            self.assertIn("[[01_Test\\|Test Note]]", content)
            self.assertIn("`wiki-ingest`", content)

    def test_web_studio_helpers_and_path_safety(self) -> None:
        info = build_vault_summary(ROOT / "KnowledgeVault", ROOT / "profiles")
        self.assertGreaterEqual(info["note_count"], 3)
        self.assertGreaterEqual(len(info["profiles"]), 12)
        with self.assertRaises(PermissionError):
            _safe_resolve(ROOT / "KnowledgeVault", "../../etc/passwd")

        sample_dir = ROOT / "KnowledgeVault" / "Fitness" / "Tan-Chengyi-Biomechanics"
        zip_name, payload = build_export_zip_bytes(sample_dir, "notion")
        self.assertTrue(zip_name.endswith("_notion_knowscribe.zip"))
        with zipfile.ZipFile(io.BytesIO(payload), "r") as zf:
            names = zf.namelist()
            self.assertIn("01_Back_Training_Mastery.md", names)
            self.assertTrue(any(n.endswith(".png") for n in names))

    def test_auditor_detects_violations_and_prunes_orphans(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            assets = root / "assets" / "demo"
            assets.mkdir(parents=True)
            (assets / "used.png").write_bytes(b"\x89PNG\r\n\x1a\n")
            (assets / "orphan.png").write_bytes(b"\x89PNG\r\n\x1a\n")
            note = root / "note.md"
            note.write_text(
                "---\ntitle: Test\n---\n\n# Valid Title\n\n## 中文标题违规\n\n本视频介绍了基础动作。\n\n![[assets/demo/used.png|260]]\n",
                encoding="utf-8",
            )
            rep = audit_note(note, assets_dir=assets, prune_orphans=True)
            self.assertFalse(rep["passed"])
            self.assertEqual(len(rep["cjk_headings"]), 1)
            self.assertEqual(rep["missing_timestamp_links"], 1)
            self.assertIn("本视频介绍了", rep["slop_hits"])
            self.assertEqual(rep["pruned_orphans"], ["orphan.png"])
            self.assertFalse((assets / "orphan.png").exists())

    def test_standalone_cli_pipeline_mocked_end_to_end(self) -> None:
        self.assertEqual(
            build_video_jump_url("https://www.bilibili.com/video/BV128bX6eExV/", 125),
            "https://www.bilibili.com/video/BV128bX6eExV/?t=125",
        )
        self.assertEqual(
            build_video_jump_url("https://www.youtube.com/watch?v=GKoKNYaBvM0", 90),
            "https://youtu.be/GKoKNYaBvM0?t=90",
        )

        def _fake_extract(video_path: Path, ts: float, out_png: Path, window_sec: float = 2.0, samples: int = 5) -> Path:
            out_png.parent.mkdir(parents=True, exist_ok=True)
            Image.new("RGB", (360, 640), color=(30, 80, 120)).save(out_png)
            return out_png

        fake_client = MagicMock()
        s1_payload = {
            "title_en": "Dumbbell Lateral Raise Mechanics",
            "one_line_summary_zh": "胸廓吸气撑满与肩胛平面侧平举力学拆解。",
            "new_notations": {},
            "sections": [
                {
                    "section_title_en": "Thoracic Bracing and Scapular Plane",
                    "start_sec": 0,
                    "end_sec": 240,
                    "must_preserve_points": ["吸气撑满胸廓不下泄", "手腕中立避免上斜方代偿"],
                    "keyframes": [
                        {"timestamp_sec": 95, "slug": "right_braced", "label_en": "✅ Braced Lateral Raise", "visual_goal": "side raise form"}
                    ],
                }
            ],
        }
        vlm_verdict = {"keep": True, "score": 9, "reason": "clear side raise", "caption_zh": "肩胛平面侧平举，胸廓撑满无耸肩", "retry_offset_sec": None}
        s2_md = (
            "## Thoracic Bracing and Scapular Plane\n\n"
            "侧平举时应先吸气撑满胸廓并维持中立手腕，在肩胛平面内平稳外展。\n\n"
            "| ✅ Braced Lateral Raise |\n"
            "| :---: |\n"
            "| ![[assets/test_note/right_braced.png\\|260]] |\n"
            "| [▶ 01:35](https://www.bilibili.com/video/BV128bX6eExV/?t=95) 肩胛平面侧平举，胸廓撑满无耸肩 |"
        )
        graph_payload = {
            "nodes": [
                {"id": "C1", "label": "Thoracic Bracing"},
                {"id": "C2", "label": "Scapular Plane Abduction"},
                {"id": "C3", "label": "Neutral Wrist"},
            ],
            "edges": [
                {"from": "C1", "to": "C2", "label": "stabilizes"},
                {"from": "C3", "to": "C2", "label": "prevents trap takeover"},
            ],
        }
        r1, rv, r2, rg = MagicMock(), MagicMock(), MagicMock(), MagicMock()
        r1.choices = [MagicMock(message=MagicMock(content=json.dumps(s1_payload, ensure_ascii=False)))]
        rv.choices = [MagicMock(message=MagicMock(content=json.dumps(vlm_verdict, ensure_ascii=False)))]
        r2.choices = [MagicMock(message=MagicMock(content=s2_md))]
        rg.choices = [MagicMock(message=MagicMock(content=json.dumps(graph_payload, ensure_ascii=False)))]
        fake_client.chat.completions.create.side_effect = [r1, rv, r2, rg]

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            work_dir = root / "work"
            work_dir.mkdir()
            fake_mp4 = work_dir / "video.mp4"
            fake_mp4.write_bytes(b"0" * 200_000)
            (work_dir / "transcript.json").write_text(
                json.dumps(
                    {
                        "source": "mock",
                        "segments": [
                            {"start": "00:15", "start_sec": 15, "text": "侧平举的核心在于吸气撑满胸廓，避免耸肩代偿。"},
                            {"start": "01:35", "start_sec": 95, "text": "手腕保持中立，在肩胛平面内向两侧送出哑铃。"},
                        ],
                    },
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            out_md = root / "vault" / "test_note.md"
            with patch("knowscribe.perception.visual_judge.extract_best_frame_at", side_effect=_fake_extract):
                res = run_standalone_pipeline(
                    source_url="https://www.bilibili.com/video/BV128bX6eExV/",
                    profile_path=ROOT / "profiles" / "fitness_biomechanics.yaml",
                    out_md=out_md,
                    work_dir=work_dir,
                    local_video=fake_mp4,
                    llm_client=fake_client,
                    vlm_client=fake_client,
                    export_to="anki",
                    export_out=root / "exports" / "anki",
                )
            self.assertTrue(res["audit"]["passed"])
            self.assertEqual(res["audit"]["embed_count"], 1)
            self.assertEqual(res["audit"]["timestamp_link_count"], 1)
            self.assertEqual(res["audit"]["orphan_pngs"], [])
            self.assertTrue(Path(res["export"]["deck_file"]).exists())
            generated_text = out_md.read_text(encoding="utf-8")
            self.assertIn("## Concept Relationship Graph", generated_text)
            self.assertIn("flowchart LR", generated_text)
            self.assertIn("Thoracic Bracing", generated_text)

    def test_knowledge_graph_markdown_canvas_and_html(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            series = Path(td) / "MiniCourse"
            series.mkdir()
            (series / "01_Foundations.md").write_text(
                "---\ntitle: \"01 Foundations\"\nmodule: \"Module I\"\ntags:\n  - biomechanics\n  - torque\n---\n\n"
                "# 01 Foundations\n\n## Scapular Plane Mechanics\n\nNext: [[02_Application]].\n",
                encoding="utf-8",
            )
            (series / "02_Application.md").write_text(
                "---\ntitle: \"02 Application\"\nmodule: \"Module II\"\ntags:\n  - hypertrophy\n---\n\n"
                "# 02 Application\n\n## Pressing Mechanics\n\nBuilds on [[01_Foundations]].\n",
                encoding="utf-8",
            )
            (series / "03_Rehab.md").write_text(
                "---\ntitle: \"03 Rehab\"\nmodule: \"Module II\"\ntags:\n  - torque\n---\n\n"
                "# 03 Rehab\n\n## Scapular Plane Recovery\n\nRestores shoulder mobility.\n",
                encoding="utf-8",
            )

            graph = build_knowledge_graph(series)
            self.assertEqual(len(graph["nodes"]), 3)
            edge_kinds = {e["kind"] for e in graph["edges"]}
            self.assertIn("reference", edge_kinds)
            self.assertIn("sequence", edge_kinds)
            self.assertIn("shared_concept", edge_kinds)

            canvas = render_obsidian_canvas(graph)
            text_nodes = [n for n in canvas["nodes"] if n["type"] == "text"]
            group_nodes = [n for n in canvas["nodes"] if n["type"] == "group"]
            self.assertEqual(len(text_nodes), 3)
            self.assertGreaterEqual(len(group_nodes), 2)
            self.assertIn("[[01_Foundations|", text_nodes[0]["text"])
            self.assertGreaterEqual(len(canvas["edges"]), 2)

            file_canvas = render_obsidian_canvas(graph, path_prefix="Demo/MiniCourse", card_mode="file")
            file_nodes = [n for n in file_canvas["nodes"] if n["type"] == "file"]
            self.assertEqual(file_nodes[0]["file"], "Demo/MiniCourse/01_Foundations.md")

            html_doc = render_graph_html(graph)
            self.assertTrue(html_doc.lower().startswith("<!doctype html>"))
            self.assertNotIn("cdn.jsdelivr.net", html_doc)
            self.assertIn("01_Foundations", html_doc)

            out_dir = Path(td) / "graph_out"
            res = export_vault(series, "graph", out_dir)
            self.assertTrue(Path(res["markdown_file"]).exists())
            self.assertTrue(Path(res["canvas_file"]).exists())
            self.assertTrue(Path(res["html_file"]).exists())

            bad_client = MagicMock()
            bad_resp = MagicMock()
            bad_resp.choices = [MagicMock(message=MagicMock(content="not valid json"))]
            bad_client.chat.completions.create.return_value = bad_resp
            self.assertEqual(generate_concept_graph_section("# Note", client=bad_client, model="mock-model"), "")

    def test_diagnostics_doctor_and_asr_mirrors(self) -> None:
        urls = get_sensevoice_candidate_urls()
        self.assertGreaterEqual(len(urls), 2)
        self.assertIn("github.com/k2-fsa/sherpa-onnx", urls[0])
        self.assertIn("--cookies-from-browser", format_actionable_error("Sign in to confirm you're not a bot"))
        self.assertIn("LLM_API_KEY", format_actionable_error("Missing LLM_API_KEY"))
        doc = run_doctor(ROOT)
        self.assertIn("checks", doc)
        self.assertTrue(any(c["name"] == "python" and c["ok"] for c in doc["checks"]))

    def test_batch_playlist_and_course_orchestrators(self) -> None:
        self.assertTrue(is_playlist_url("https://www.youtube.com/playlist?list=PL123"))
        self.assertTrue(is_playlist_url("https://space.bilibili.com/2078781964/lists/123"))
        self.assertFalse(is_playlist_url("https://www.bilibili.com/video/BV1ww4m1q7vU/"))

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            out_dir = root / "Series"
            work_dir = root / "work"

            def _fake_single(**kwargs: object) -> dict[str, object]:
                out_md = kwargs["out_md"]
                assert isinstance(out_md, Path)
                out_md.parent.mkdir(parents=True, exist_ok=True)
                out_md.write_text("---\ntitle: Demo Ep\ntags:\n  - torque\n---\n\n# Demo Ep\n\n## Core Mechanics\n\nBody text.\n", encoding="utf-8")
                return {"note": str(out_md), "audit": {"passed": True}}

            entries = [
                {"id": "BV1", "title": "Episode One", "url": "https://www.bilibili.com/video/BV1111111111/"},
                {"id": "BV2", "title": "Episode Two", "url": "https://www.bilibili.com/video/BV2222222222/"},
            ]
            with patch("knowscribe.batch.run_standalone_pipeline", side_effect=_fake_single):
                rep = run_batch_pipeline(
                    "https://space.bilibili.com/2078781964/lists/123",
                    profile_path=ROOT / "profiles" / "fitness_biomechanics.yaml",
                    out_dir=out_dir,
                    work_dir=work_dir,
                    video_entries=entries,
                )
            self.assertEqual(rep["notes_count"], 2)
            self.assertTrue((out_dir / "00_Series_Overview.md").is_file())
            self.assertTrue((out_dir / "00_Knowledge_Graph.md").is_file())
            self.assertTrue((out_dir / "00_Knowledge_Graph.canvas").is_file())

            # Course runner with local HTML snapshot and mocked PDF/synthesis
            course_html = root / "course.html"
            course_html.write_text(
                '<html><head><title>Mini RL</title></head><body><a href="https://example.edu/lec-1.pdf">Lec 1</a></body></html>',
                encoding="utf-8",
            )
            c_out = root / "CourseOut"

            def _fake_pdf(url: str, dest: Path) -> Path:
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(b"%PDF-1.4 mock")
                return dest

            def _fake_slides(pdf: Path, out_json: Path, render_dir: Path | None = None) -> list[dict[str, object]]:
                out_json.parent.mkdir(parents=True, exist_ok=True)
                out_json.write_text("[]", encoding="utf-8")
                return []

            def _fake_syn(**kwargs: object) -> Path:
                p = kwargs["out_md"]
                assert isinstance(p, Path)
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text("---\ntitle: Lec 1\ntags:\n  - mdp\n---\n\n# Lec 1\n\n## Basics\n\nContent.\n", encoding="utf-8")
                return p

            with (
                patch("knowscribe.batch._download_pdf", side_effect=_fake_pdf),
                patch("knowscribe.batch.extract_pdf_slides", side_effect=_fake_slides),
                patch("knowscribe.batch.run_two_stage_synthesis", side_effect=_fake_syn),
            ):
                crep = run_course_pipeline(
                    "https://example.edu/rl/",
                    profile_path=ROOT / "profiles" / "academic_math.yaml",
                    out_dir=c_out,
                    work_dir=root / "cwork",
                    html_path=course_html,
                )
            self.assertEqual(crep["notes_count"], 1)
            self.assertTrue((c_out / "00_Series_Overview.md").is_file())
            self.assertTrue((c_out / "00_Knowledge_Graph.canvas").is_file())

    def test_web_studio_job_manager_validation(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            jm = JobManager(Path(td) / "Vault", ROOT / "profiles", work_root=Path(td) / "jobs")
            with self.assertRaises(ValueError):
                jm.submit({"url": "not-a-url"})
            with self.assertRaises(PermissionError):
                jm.submit({"url": "https://youtu.be/abc12345678", "out": "../../etc/passwd"})

    def test_vault_linter_and_topic_merger(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            v = Path(td) / "Vault"
            (v / "assets").mkdir(parents=True)
            (v / "assets" / "ok.png").write_bytes(b"\x89PNG\r\n\x1a\n")
            (v / "assets" / "orphan.png").write_bytes(b"\x89PNG\r\n\x1a\n")
            n1 = v / "01_A.md"
            n2 = v / "02_B.md"
            n1.write_text(
                "---\ntitle: Note A\ntags:\n  - biomechanics\n---\n\n# Note A\n\n## Shoulder Plane Alignment\n\n"
                "![[assets/ok.png]]\n\nSee [[Missing_Link]].\n",
                encoding="utf-8",
            )
            n2.write_text(
                "---\ntitle: Note B\ntags:\n  - biomechanics\n---\n\n# Note B\n\n## Shoulder Plane Alignment\n\n"
                "Independent note with same H2 section.\n",
                encoding="utf-8",
            )
            rep = lint_vault(v)
            self.assertFalse(rep["passed"])
            self.assertEqual(len(rep["broken_wikilinks"]), 1)
            self.assertEqual(len(rep["orphan_pngs"]), 1)
            self.assertEqual(len(rep["merge_candidates"]), 1)

            fake_client = MagicMock()
            merged_resp = MagicMock()
            merged_resp.choices = [
                MagicMock(
                    message=MagicMock(
                        content=(
                            "# Unified Shoulder Guide\n\n## Shoulder Plane Alignment\n\n"
                            "![[assets/merged/01_a_ok.png]]\n\n"
                            "> [!note] Cross-Source Comparison\n> Source A emphasizes 30-degree plane; Source B adds scapular upward rotation.\n"
                        )
                    )
                )
            ]
            fake_client.chat.completions.create.return_value = merged_resp
            out_md = Path(td) / "Out" / "merged.md"
            mrep = merge_notes_by_topic(
                [n1, n2],
                out_md=out_md,
                topic_title="Unified Shoulder Guide",
                include_concept_graph=False,
                llm_client=fake_client,
                llm_model="mock",
            )
            self.assertTrue(mrep["audit"]["passed"])
            self.assertTrue((Path(td) / "Out" / "wiki_log.md").is_file())
            self.assertIn("Cross-Source Comparison", out_md.read_text(encoding="utf-8"))

    def test_podcast_generator_and_web_quiz_cards(self) -> None:
        quiz = build_quiz_cards(ROOT / "KnowledgeVault" / "Fitness" / "Tan-Chengyi-Biomechanics")
        self.assertGreaterEqual(quiz["count"], 1)
        self.assertIn("question", quiz["cards"][0])

        with tempfile.TemporaryDirectory() as td:
            fake_client = MagicMock()
            pod_resp = MagicMock()
            pod_resp.choices = [
                MagicMock(
                    message=MagicMock(
                        content=json.dumps(
                            {
                                "title": "Back Mechanics Review",
                                "turns": [
                                    {"speaker": "A", "text": "Why does pulling too low shift load to upper traps?"},
                                    {"speaker": "B", "text": "Once the humerus passes chin level, anterior humeral glide takes over."},
                                ],
                            }
                        )
                    )
                )
            ]
            fake_client.chat.completions.create.return_value = pod_resp
            out_dir = Path(td) / "pod"
            res = export_to_podcast(
                ROOT / "KnowledgeVault" / "Fitness" / "Tan-Chengyi-Biomechanics" / "01_Back_Training_Mastery.md",
                out_dir,
                language="en",
                script_only=True,
                llm_client=fake_client,
                llm_model="mock",
            )
            self.assertEqual(res["turns_count"], 2)
            self.assertTrue(Path(res["script_markdown"]).is_file())
            self.assertTrue(Path(res["script_json"]).is_file())

            # Verify SiliconFlow voice auto-prefixing & MiniMax t2a_v2 hex decoder
            va, vb = _resolve_openai_tts_voices("FunAudioLLM/CosyVoice2-0.5B", "https://api.siliconflow.cn/v1")
            self.assertEqual((va, vb), ("FunAudioLLM/CosyVoice2-0.5B:alex", "FunAudioLLM/CosyVoice2-0.5B:anna"))

            fake_mm_resp = MagicMock(status_code=200)
            fake_mm_resp.json.return_value = {"base_resp": {"status_code": 0}, "data": {"audio": b"ID3mockmp3bytes".hex()}}
            with (
                patch.dict("os.environ", {"MINIMAX_API_KEY": "test-key"}, clear=False),
                patch("knowscribe.exporters.podcast.requests.post", return_value=fake_mm_resp),
            ):
                clips = _render_minimax_tts_clips([{"speaker": "A", "text": "Hello"}], Path(td), "zh")
                self.assertEqual(len(clips), 1)
                self.assertEqual(clips[0].read_bytes(), b"ID3mockmp3bytes")

    def test_arxiv_paper_and_video_joint_compiler(self) -> None:
        self.assertEqual(extract_arxiv_id("https://arxiv.org/abs/2410.24164v1"), "2410.24164v1")
        self.assertEqual(extract_arxiv_id("2410.24164"), "2410.24164")

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            fake_pdf = root / "paper.pdf"
            fake_pdf.write_bytes(b"%PDF-1.4 mock")
            out_md = root / "vault" / "pi0_paper.md"

            def _fake_extract(pdf: Path, out_json: Path, render_dir: Path | None = None, scale: float = 1.6) -> list[dict[str, object]]:
                out_json.parent.mkdir(parents=True, exist_ok=True)
                if render_dir:
                    render_dir.mkdir(parents=True, exist_ok=True)
                    (render_dir / "slide_01.png").write_bytes(b"\x89PNG\r\n\x1a\n")
                    (render_dir / "slide_02.png").write_bytes(b"\x89PNG\r\n\x1a\n")
                pages = [{"page": 1, "text": "Abstract: Flow matching action expert."}, {"page": 2, "text": "Figure 1 architecture."}]
                out_json.write_text(json.dumps(pages), encoding="utf-8")
                return pages

            fake_client = MagicMock()
            r1, r2 = MagicMock(), MagicMock()
            r1.choices = [
                MagicMock(
                    message=MagicMock(
                        content=json.dumps(
                            {
                                "title_en": "Pi0 Vision-Language-Action Flow Model",
                                "tags": ["vla", "flow-matching"],
                                "sections": [
                                    {"section_title_en": "Architecture and Flow Expert", "paper_pages": [1, 2], "key_visual_pages": [2], "spoken_focus": "action chunking"}
                                ],
                            }
                        )
                    )
                )
            ]
            r2.choices = [
                MagicMock(
                    message=MagicMock(
                        content="## Architecture and Flow Expert\n\nUses flow matching $\\dot{x}=v_\\theta(x,t)$.\n\n![[assets/pi0_paper/slide_02.png]]\n"
                    )
                )
            ]
            fake_client.chat.completions.create.side_effect = [r1, r2]

            with patch("knowscribe.paper.extract_pdf_slides", side_effect=_fake_extract):
                rep = run_paper_pipeline(
                    "2410.24164",
                    out_md=out_md,
                    work_dir=root / "work",
                    local_pdf=fake_pdf,
                    include_concept_graph=False,
                    llm_client=fake_client,
                    llm_model="mock",
                )
            self.assertTrue(rep["audit"]["passed"])
            # Unused rendered slide_01.png must have been pruned automatically (0 orphans)
            self.assertFalse((root / "vault" / "assets" / "pi0_paper" / "slide_01.png").exists())
            self.assertTrue((root / "vault" / "assets" / "pi0_paper" / "slide_02.png").exists())


if __name__ == "__main__":
    unittest.main()
