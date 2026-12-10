---
name: knowscribe
description: Multimodal, anti-AI-slop Course-to-Knowledge skill for Antigravity, Claude Code, Cursor & Codex. Synthesizes university courses, YouTube playlists, and Bilibili series into Obsidian Bases-ready knowledge graphs (Textbook, Fabric Wisdom, Karpathy LLM-Wiki, or Feynman Active-Recall modes) with verified visual frames, clickable `?t=sec` deep links, and 1-command export to Notion, Logseq, SiYuan, Yuque, Feishu, Anki & Mindmap.
---

# KnowScribe Agent Skill (v2.0)

Use this skill whenever the user asks to deeply summarize a university lecture series, YouTube playlist, Bilibili channel, podcast/talk, or technical tutorial into a durable personal knowledge base.

KnowScribe fuses the strongest patterns from modern open-source PKM & summarization ecosystems:
- **Official Obsidian Skills (`obsidianmd/obsidian-skills`)**: clean Bases-compatible YAML properties (`title`, `profile`, `mode`, `created`, `status`, `tags`), relative `![[assets/...]]` embeds, and `[[wikilinks]]`.
- **Karpathy LLM-Wiki / `claude-obsidian`**: compound knowledge into cross-linked Concept & Topic-Mastery handbooks with a master `00_*_Overview.md` index and `wiki_log.md` rather than disconnected one-off files.
- **Fabric (`extract_wisdom`)**: crisp thesis, counter-intuitive insights, actionable playbooks/habits, and cited primary references (for podcasts/interviews).
- **Feynman Active Recall + Progressive Summarization**: first-principles mental models, ❌/✅ Wrong-vs-Right diagnostic contrasts, and Anki-exportable self-test Q&As.

---

## Step 1: Select Domain Profile & Synthesis Mode

1. **Load the closest YAML profile from `profiles/`** (12 built-in disciplines):
   - STEM & Engineering: `academic_math.yaml`, `code_engineering.yaml`, `hardware_electronics.yaml`
   - Health & Movement: `fitness_biomechanics.yaml`, `medicine_clinical.yaml`
   - Finance, Law & Humanities: `finance_investing.yaml`, `law_jurisprudence.yaml`, `history_humanities.yaml`
   - Creative, Language & Craft: `music_theory.yaml`, `language_learning.yaml`, `design_visual_arts.yaml`, `cooking_culinary.yaml`
2. **Pick the right synthesis mode**:
   - `textbook` *(default)*: deep zero-skip course chapter or topic-mastery handbook (best for courses, anatomy, coding, math).
   - `wisdom`: Fabric-style core thesis + counter-intuitive ideas + actionable habits + references (best for podcasts, founder talks, interviews).
   - `wiki-ingest`: Karpathy LLM-Wiki style compounding — updates existing topic notes, adds cross-note `[[wikilinks]]`, and appends an entry to `wiki_log.md`.
   - `feynman`: first-principles mental model + ❌/✅ Misconception-vs-Reality table + self-test quiz ready for `knowscribe export --to anki`.

---

## Step 2: Choose the Adaptive Ingestion Pipeline

### Path A — Slide-Backed Academic Courses (e.g., CS 285, MIT OCW, Stanford)
- **Zero video download required.**
- Discover official materials: `knowscribe crawl --url <course_url> --out data/manifest.json`
- Render vector PDF slides: `knowscribe extract-slides --pdf <pdf> --out-json <json> --render-dir <assets_dir>`
- Fetch spoken transcript & verify semester alignment: `knowscribe fetch-transcript` → `knowscribe verify-alignment`
- Embed ONLY sparse high-value diagrams/curves that prose and LaTeX cannot replace.

### Path B — Real-Video / No-Subtitle Series (e.g., Bilibili Coaching, Hardware Bench, Cooking)
- Filter out non-instructional vlogs/promos first when ingesting a full creator channel.
- Download temporary `height<=720` cache into `.gitignore`d `data/`, and split audio into 6–8 min mono MP3 chunks via `imageio-ffmpeg`.
- Listen to **100% of spoken audio** (or transcribe via Tier-3 ASR) so domain terminology, exact numbers, and subtle caveats never hallucinate.
- Extract sharpness-selected frames with `knowscribe keyframe --video <mp4> --timestamp <sec> --out <png>`, **visually inspect every kept PNG**, and delete unused candidates (0 orphans).
- For multi-video channels with overlapping topics, **deduplicate into Topic-Mastery Handbooks** rather than repetitive 1-note-per-video dumps.
- After user review, clear temporary `data/` raw video cache (cropped PNGs stay safely inside the Vault).

---

## Step 3: Enforce Non-Negotiable Quality Standards

1. **English headings (`#`–`####`), natural target-language prose** (e.g., crisp Chinese with inline English technical terms).
2. **Zero AI speaker-attribution or classroom meta-talk**: NEVER write `"XX说 / XX强调 / XX特意说明 / 课上举了个例子 / 课上有同学问 / 老师指出 / UP主认为 / 本视频介绍了"` in body prose. State insights, edge cases, counterexamples, and Q&A directly as first-class textbook knowledge (keep instructor/creator attribution strictly in YAML frontmatter and top source tables, and keep standard academic paper citations like `(Smith et al., 2023)`).
3. **Clickable video deep links under EVERY real-video keyframe**:
   - Bilibili: `[▶ MM:SS](https://www.bilibili.com/video/BV.../?t=<seconds>) <concise explanation>`
   - YouTube: `[▶ MM:SS](https://youtu.be/<id>?t=<seconds>) <concise explanation>`
4. **Aspect-ratio aware Markdown tables**:
   - Vertical `9:16` shots: `![[assets/.../img.png\|260]]` (ideal for side-by-side ❌ Wrong vs. ✅ Right pairs).
   - Widescreen `16:9` shots: `![[assets/.../img.png\|560]]` (single) or `\|360` (side-by-side pair).
5. **Structured YAML frontmatter (Obsidian Bases compatible)**: always include `title`, `profile`, `mode`, `source`/`channel`, and `tags`.

---

## Step 4: Generate Knowledge Graph, Export & Run Final Audit

```bash
# Build cross-note Mermaid graph + Obsidian .canvas whiteboard for the finished series
knowscribe graph ./KnowledgeVault/<Domain>/<Series> --canvas-prefix <Domain>/<Series> --no-html

# Run whole-vault LLM-Wiki linter (broken links, orphan notes/PNGs, duplicate merge candidates)
knowscribe lint ./KnowledgeVault

# Optional: merge related notes with Cross-Source Comparison, or generate dual-host review podcast
knowscribe merge note1.md note2.md --out ./KnowledgeVault/Unified_Guide.md
knowscribe podcast ./KnowledgeVault/<Domain>/<Series> --out-dir ./exports/podcast --lang zh

# Export to Notion, Logseq, SiYuan, Yuque/Feishu, Anki, Mindmap, Graph, or ALL at once
knowscribe export ./KnowledgeVault/<Domain>/<Series> --to all --out ./exports/all

# Optional direct API push
knowscribe sync --note ./KnowledgeVault/<path/to/note.md> --to notion
knowscribe sync --note ./KnowledgeVault/<path/to/note.md> --to siyuan
```

### Mandatory Pre-Delivery Audit Checklist
- [ ] **0 missing image embeds** & **0 orphan PNGs** in `assets/`
- [ ] **0 CJK characters** in any `#`–`####` Markdown heading
- [ ] **0 broken `[[wikilinks]]`** across notes and `00_Vault_Home.md`
- [ ] **100% of real-video images** paired with exact clickable `[▶ MM:SS](...?t=<sec>)` jump links
- [ ] **0 AI speaker-attribution slop phrases** in body prose
