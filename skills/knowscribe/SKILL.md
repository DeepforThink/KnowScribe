---
name: knowscribe
description: Turn university video courses, YouTube playlists, and Bilibili instructional series into textbook-grade, anti-AI-slop Markdown study notes with verified slide diagrams or real-video keyframes, clickable video timestamp jump links, and 1-command export to Obsidian, Notion, Logseq, SiYuan, Yuque, Feishu, Anki & Mindmap.
---

# KnowScribe Agent Skill

Use this skill whenever the user asks to deeply summarize a university lecture series, technical playlist, fitness/biomechanics tutorial channel, finance analysis series, or music theory course into a durable personal knowledge base.

## Choose the Right Pipeline

1. **Slide-Backed Academic Courses** (e.g., Berkeley CS 285, Stanford CS 229, MIT OCW):
   - **Zero video download required.**
   - Run `knowscribe crawl --url <course_url> --out data/manifest.json` to discover official PDF slides, discussion proof handouts, homeworks, and playlist links.
   - Render vector/formula slides via `knowscribe extract-slides --pdf <pdf> --out-json <json> --render-dir <assets_dir>`.
   - Fetch subtitles via `knowscribe fetch-transcript` and verify term alignment via `knowscribe verify-alignment`.
   - Embed ONLY sparse, high-value diagrams/plots that prose & LaTeX cannot replace.

2. **Real-Video / No-Subtitle Coaching Series** (e.g., Bilibili fitness coaching, cooking, hardware teardowns):
   - Download local temporary cache (`height<=720`) via `yt-dlp` into `.gitignore`d `data/`, and split spoken audio into 6–8 minute mono MP3 chunks via `imageio-ffmpeg`.
   - Listen to 100% of spoken audio chunks (or transcribe with Tier-3 ASR) to capture exact terminology, numerical formulas, and coaching cues.
   - Extract sharpness-filtered keyframes at exact demonstration moments using `knowscribe keyframe --video <mp4> --timestamp <sec> --out <png>` and **visually inspect every kept PNG**. Delete unused candidate PNGs (0 orphans).
   - For multi-video channels with overlapping topics, deduplicate into **Topic-Mastery Handbooks** rather than fragmented 1-note-per-video dumps.
   - Once the user reviews and approves the notes, clear the temporary `data/` raw video cache (all cropped PNG assets live independently in the Vault).

## Strict Writing & Visual Standards

- **English headings, natural Chinese (or target-language) prose**: All `#`–`####` Markdown headings MUST be in English.
- **Zero AI speaker-attribution slop**: Never repeatedly write `"XX说 / XX强调 / XX给出 / UP主认为 / 本视频介绍了"` in body prose. Keep creator attribution strictly in YAML frontmatter and top source tables.
- **Clickable video deep links under EVERY real-video keyframe**:
  - Bilibili: `[▶ MM:SS](https://www.bilibili.com/video/BV.../?t=<seconds>) <concise explanation>`
  - YouTube: `[▶ MM:SS](https://youtu.be/<id>?t=<seconds>) <concise explanation>`
- **Aspect-ratio aware Obsidian tables**:
  - Vertical `9:16` frames: use `\|260` width inside Markdown tables (side-by-side Wrong vs. Right comparisons look crisp).
  - Widescreen `16:9` frames: use `\|560` (single) or `\|360` (side-by-side pair).
- **Load the matching Domain Profile** from `profiles/*.yaml` (`academic_math`, `code_engineering`, `fitness_biomechanics`, `finance_investing`, `music_theory`) before writing.

## Export to Any Note-Taking App (1 Command)

After authoring notes in Obsidian-native Markdown, export to any other knowledge app with:

```bash
# Single target: notion | logseq | siyuan | anki | mindmap | markdown | github | yuque | feishu
knowscribe export ./KnowledgeVault/<Domain>/<Series> --to notion --out ./exports/notion

# Export to ALL supported formats at once
knowscribe export ./KnowledgeVault/<Domain>/<Series> --to all --out ./exports/all

# Optional direct API sync (configure .env first)
knowscribe sync --note ./KnowledgeVault/<path/to/note.md> --to notion
knowscribe sync --note ./KnowledgeVault/<path/to/note.md> --to siyuan
```

## Final Quality Audit Checklist (Run Before Delivery)

1. Zero missing image embeds and zero orphan PNGs in `assets/`.
2. Zero CJK characters in any `#`–`####` Markdown heading.
3. Zero broken `[[wikilinks]]`.
4. Every real-video image has a matching clickable `[▶ MM:SS](...?t=<sec>)` jump link directly beneath it.
5. Zero repetitive speaker-attribution phrases in body prose.
