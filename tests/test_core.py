"""Core unit tests for KnowScribe (pipeline + multi-app exporters)."""

from __future__ import annotations

import io
import tempfile
import unittest
import zipfile
from pathlib import Path

import yaml

from knowscribe.exporters import SUPPORTED_TARGETS, export_vault, init_obsidian_vault
from knowscribe.exporters.notion import markdown_to_notion_blocks
from knowscribe.ingestors.alignment import check_material_video_alignment
from knowscribe.ingestors.course_crawler import crawl_course_page
from knowscribe.ingestors.media_fetcher import extract_youtube_id, format_timestamp
from knowscribe.synthesis.course_memory import load_course_memory, update_course_memory
from knowscribe.synthesis.insight_miner import extract_spoken_anchors
from knowscribe.synthesis.note_writer import SYNTHESIS_MODES, append_wiki_log
from knowscribe.web import _safe_resolve, build_export_zip_bytes, build_vault_summary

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
        self.assertGreaterEqual(info["note_count"], 40)
        self.assertGreaterEqual(len(info["profiles"]), 12)
        with self.assertRaises(PermissionError):
            _safe_resolve(ROOT / "KnowledgeVault", "../../etc/passwd")

        sample_dir = ROOT / "KnowledgeVault" / "Fitness" / "Tan-Chengyi-Biomechanics"
        zip_name, payload = build_export_zip_bytes(sample_dir, "notion")
        self.assertTrue(zip_name.endswith("_notion_knowscribe.zip"))
        with zipfile.ZipFile(io.BytesIO(payload), "r") as zf:
            names = zf.namelist()
            self.assertIn("00_Tan_Chengyi_Training_Overview.md", names)
            self.assertTrue(any(n.endswith(".png") for n in names))


if __name__ == "__main__":
    unittest.main()
