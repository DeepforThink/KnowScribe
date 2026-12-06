"""Core unit tests for KnowScribe."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import yaml

from knowscribe.exporters.obsidian import init_obsidian_vault
from knowscribe.ingestors.alignment import check_material_video_alignment
from knowscribe.ingestors.course_crawler import crawl_course_page
from knowscribe.ingestors.media_fetcher import extract_youtube_id, format_timestamp
from knowscribe.synthesis.course_memory import load_course_memory, update_course_memory
from knowscribe.synthesis.insight_miner import extract_spoken_anchors

ROOT = Path(__file__).resolve().parent.parent


class TestKnowScribeCore(unittest.TestCase):
    def test_all_domain_profiles_valid(self) -> None:
        profiles = sorted((ROOT / "profiles").glob("*.yaml"))
        self.assertGreaterEqual(len(profiles), 5)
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


if __name__ == "__main__":
    unittest.main()
