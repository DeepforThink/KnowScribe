<div align="center">

<img src="assets/logo.png" width="96" alt="KnowScribe Logo" />

# KnowScribe

**Turn video courses and instructional series into durable Markdown study notes.**

**English** | [简体中文](README.zh-CN.md)

[![License: MIT](https://img.shields.io/badge/License-MIT-3b82f6?style=flat-square)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776ab?style=flat-square)](pyproject.toml)
[![Profiles: 12](https://img.shields.io/badge/Profiles-12%20Domains-10b981?style=flat-square)](profiles/)
[![GitHub Stars](https://img.shields.io/github/stars/DeepforThink/KnowScribe?style=flat-square&color=f59e0b)](https://github.com/DeepforThink/KnowScribe/stargazers)

[Why KnowScribe](#why-knowscribe) · [Examples](#included-examples) · [Quick Start](#quick-start--deployment) · [Exporters](#multi-app-exporters) · [Architecture](#architecture)

</div>

---

## Why KnowScribe

Most video summarizers optimize for **brevity**: compress an hour-long lecture into five bullet points so you can skip watching. That works for casual browsing, but when you actually want to learn a technical or physical skill, compression strips out the exact parts that make things click — intermediate math steps, edge-case caveats, visual form demonstrations, and off-slide remarks from the instructor.

**KnowScribe** optimizes for **mastery and long-term review** instead:

| | Typical TL;DR Summarizers | KnowScribe |
| :--- | :--- | :--- |
| **Input** | Single video URL / subtitle text | Official course PDFs + playlists, or full audio + video frames when no subtitles exist |
| **Alignment** | Summarizes whatever URL is pasted | `verify-alignment` flags term/edition mismatches (e.g., Spring 2026 slides vs. Fall 2023 video) |
| **Visuals** | Text-only or random screenshots | Vector-rendered slide figures, or sharpness-filtered keyframes with clickable `?t=<sec>` jump links |
| **Ownership** | Trapped in a web viewer | Plain local Markdown + Obsidian `.canvas` knowledge graphs, exportable to Notion, Logseq, SiYuan, Yuque/Feishu, Anki & Mindmap |

---

## Included Examples

To keep repository clones lightweight, [`KnowledgeVault/`](KnowledgeVault/) ships **1 flagship showcase note per video modality** (3 notes · 33 verified visuals) plus a [Vault Home](KnowledgeVault/00_Vault_Home.md) and [Knowledge Graph](KnowledgeVault/00_Knowledge_Graph.md). Open [`KnowledgeVault/`](KnowledgeVault/) in Obsidian or run `knowscribe serve` to browse, inspect graphs, run new jobs, and export ZIPs.

| Modality | Source Type | Showcase Sample | Visuals |
| :--- | :--- | :--- | :--- |
| **University Course (Slides + Transcript)** | Official PDF slides + transcript (0 video downloads) | [CS 285 Lec 03 — Flow Matching, Action Chunking & π₀](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/03_Behavioral_Cloning_Part2.md) | 3 vector slide figures |
| **16:9 No-Subtitle Long-Form** | Bilibili anatomy lecture (full offline ASR + keyframes) | [Haoren Songsong Ep 10 — Shoulder Biomechanics](KnowledgeVault/Fitness/Haoren-Songsong-Fitness/10_Anatomy_Ep3_Shoulder_Training.md) | 11 frames · 11 `?t=` jump links |
| **9:16 Real-Gym Coaching** | Multi-video deduplicated mastery guide (vlogs filtered) | [Tan Chengyi Ch 01 — Back Training Mastery](KnowledgeVault/Fitness/Tan-Chengyi-Biomechanics/01_Back_Training_Mastery.md) | 19 frames · 19 `?t=` jump links |

### Sample Outputs from `KnowledgeVault/`

**Slide-backed university course (CS 285 Lecture 3):**

<table>
<tr>
<td align="center" width="50%">
<img src="KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/assets/lec03/slide_18.png" alt="pi0 architecture" /><br/>
<sub><a href="KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/03_Behavioral_Cloning_Part2.md">Lecture 3</a> — π₀ VLM + Flow Matching Action Expert</sub>
</td>
<td align="center" width="50%">
<img src="KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/assets/lec03/slide_15.png" alt="Flow Matching ODE" /><br/>
<sub><a href="KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/03_Behavioral_Cloning_Part2.md">Lecture 3</a> — Flow Matching Vector Field &amp; ODE Integration</sub>
</td>
</tr>
</table>

**16:9 no-subtitle anatomy lecture (Haoren Songsong Ep 10):**

<table>
<tr>
<td align="center" width="33%">
<img src="KnowledgeVault/Fitness/Haoren-Songsong-Fitness/assets/ep10/cable_vs_db_moment_arm.png" alt="Cable vs DB moment arm" /><br/>
<sub><a href="KnowledgeVault/Fitness/Haoren-Songsong-Fitness/10_Anatomy_Ep3_Shoulder_Training.md">Ep 10</a> · <a href="https://www.bilibili.com/video/BV167LAzaE14/?t=2032">33:52</a> Cable vs. DB moment arm</sub>
</td>
<td align="center" width="33%">
<img src="KnowledgeVault/Fitness/Haoren-Songsong-Fitness/assets/ep10/mid_delt_vs_supraspinatus.png" alt="Mid delt vs supraspinatus" /><br/>
<sub><a href="KnowledgeVault/Fitness/Haoren-Songsong-Fitness/10_Anatomy_Ep3_Shoulder_Training.md">Ep 10</a> · <a href="https://www.bilibili.com/video/BV167LAzaE14/?t=2238">37:18</a> Mid-delt vs. supraspinatus lever</sub>
</td>
<td align="center" width="33%">
<img src="KnowledgeVault/Fitness/Haoren-Songsong-Fitness/assets/ep10/impingement_angle_curve.png" alt="Impingement angle curve" /><br/>
<sub><a href="KnowledgeVault/Fitness/Haoren-Songsong-Fitness/10_Anatomy_Ep3_Shoulder_Training.md">Ep 10</a> · <a href="https://www.bilibili.com/video/BV167LAzaE14/?t=2848">47:28</a> Subacromial clearance curve</sub>
</td>
</tr>
</table>

**9:16 real-gym form comparisons (Tan Chengyi Ch 01):**

<table>
<tr>
<td align="center" width="25%">
<img src="KnowledgeVault/Fitness/Tan-Chengyi-Biomechanics/assets/lat_pulldown/wide_wrong_trap_compensation.png" width="200" alt="Wrong wide pulldown" /><br/>
<sub>❌ <a href="https://www.bilibili.com/video/BV14QKF6FEkP/?t=182">03:02</a> Over-pulling → trap takeover</sub>
</td>
<td align="center" width="25%">
<img src="KnowledgeVault/Fitness/Tan-Chengyi-Biomechanics/assets/lat_pulldown/wide_right_bottom_chin.png" width="200" alt="Right wide pulldown" /><br/>
<sub>✅ <a href="https://www.bilibili.com/video/BV14QKF6FEkP/?t=382">06:22</a> Chin-level stop → outer lat</sub>
</td>
<td align="center" width="25%">
<img src="KnowledgeVault/Fitness/Tan-Chengyi-Biomechanics/assets/lat_pulldown/lean_back_becomes_row.png" width="200" alt="Excessive lean back" /><br/>
<sub>❌ <a href="https://www.bilibili.com/video/BV14QKF6FEkP/?t=612">10:12</a> Excess lean → becomes a row</sub>
</td>
<td align="center" width="25%">
<img src="KnowledgeVault/Fitness/Tan-Chengyi-Biomechanics/assets/lat_pulldown/trunk_right_chest_up_neutral_lumbar.png" width="200" alt="Neutral lumbar brace" /><br/>
<sub>✅ <a href="https://www.bilibili.com/video/BV14QKF6FEkP/?t=322">05:22</a> Neutral lumbar, chest up</sub>
</td>
</tr>
</table>

---

## Quick Start & Deployment

Pure Python 3.10+ (`pypdfium2` and `imageio-ffmpeg` bundle their own binaries — no Homebrew, Poppler, or Node required).

### Local Install + Web Studio

```bash
git clone https://github.com/DeepforThink/KnowScribe.git
cd KnowScribe
bash scripts/install.sh

# Check dependencies, offline ASR cache, and .env configuration
source .venv/bin/activate
knowscribe doctor

# Open local Web Studio at http://127.0.0.1:8765 (paste URL to run jobs with live progress, view graphs, export ZIPs)
knowscribe serve
```

### Docker Compose

```bash
docker compose up -d
# Web Studio runs at http://localhost:8765 with ./KnowledgeVault mounted
```

### Cloud Deploy (Render)

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/DeepforThink/KnowScribe)

Uses [`render.yaml`](render.yaml) to deploy the Web Studio (vault browser, course crawler, and multi-app ZIP exporter).

### Standalone One-Command CLI (`knowscribe run` & `knowscribe run-course`, No Agent Needed)

Install with optional offline ASR (`sherpa-onnx` + `SenseVoiceSmall` int8, automatic multi-mirror download fallback, runs locally without a cloud Whisper key) and run a single video, a full playlist/collection, or an official PDF course website end-to-end:

```bash
pip install -e ".[asr]"
cp .env.example .env   # set LLM_API_KEY, LLM_BASE_URL, LLM_MODEL (plus optional VLM_MODEL)
knowscribe doctor

# 1. Single video
knowscribe run "https://www.bilibili.com/video/BV1ww4m1q7vU/" \
  --profile profiles/fitness_biomechanics.yaml \
  --out KnowledgeVault/Fitness/07_Plateau.md \
  --export all

# 2. Full playlist / Bilibili collection (auto-builds Overview + Knowledge Graph + Obsidian .canvas)
knowscribe run "https://www.youtube.com/playlist?list=..." \
  --profile profiles/code_engineering.yaml \
  --out KnowledgeVault/Code/MySeries --max-videos 12

# 3. Official PDF course website (crawls PDFs -> renders slides -> aligns transcripts -> builds Graph)
knowscribe run-course "https://rail.eecs.berkeley.edu/deeprlcourse-sp26/" \
  --profile profiles/academic_math.yaml \
  --out-dir KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL --max-lectures 10

# 4. ArXiv paper PDF + explainer video joint deep-read
knowscribe run-paper "https://arxiv.org/abs/2410.24164" \
  --video "https://www.youtube.com/watch?v=..." \
  --out KnowledgeVault/AI-Embodied-Intelligence/Pi0_Paper_Notes.md

# 5. LLM-Wiki maintenance & active review (merge, lint, dual-host podcast)
knowscribe merge note_a.md note_b.md --out KnowledgeVault/Unified_Guide.md
knowscribe lint KnowledgeVault
knowscribe podcast KnowledgeVault/Fitness/Tan-Chengyi-Biomechanics --out-dir exports/podcast --lang zh
```

`knowscribe run` executes a checkpointed pipeline (`job_state.json`): download/audio extraction → platform captions or local offline SenseVoiceSmall ASR → Stage 1 outline & timestamp planning → Vision LLM frame verification (`visual_judge.py`, auto-rejects talking heads/blur and prunes orphans) → Stage 2 note writing with clickable `?t=` links → per-note `## Concept Relationship Graph` (Mermaid `flowchart LR`, disable via `--no-graph`) → automated quality audit & self-repair (`knowscribe audit`).

### AI Coding Agent Skill

For Antigravity, Claude Code, Codex, or Cursor, install [`skills/knowscribe/SKILL.md`](skills/knowscribe/SKILL.md):

```bash
bash scripts/install-skill.sh
```

---

## Multi-App Exporters

KnowScribe writes Obsidian Markdown as the canonical format and converts any note or folder on demand:

```bash
knowscribe export KnowledgeVault/Fitness/Tan-Chengyi-Biomechanics --to notion --out exports/notion
knowscribe export KnowledgeVault/Fitness/Haoren-Songsong-Fitness --to logseq --out exports/logseq
knowscribe export KnowledgeVault/Fitness/Haoren-Songsong-Fitness --to siyuan --out exports/siyuan
knowscribe export KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL --to anki --out exports/anki
knowscribe export KnowledgeVault/Fitness/Tan-Chengyi-Biomechanics --to mindmap --out exports/mindmap
knowscribe graph  KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL --out-dir exports/graph
knowscribe export KnowledgeVault/Fitness/Tan-Chengyi-Biomechanics --to all --out exports/all
```

Supported targets:
- `notion`: relative Markdown + assets bundle for Notion import, plus `knowscribe sync --to notion` via REST API (`NOTION_TOKEN`).
- `logseq`: `pages/` outliner blocks, `key:: value` properties, `[[Page]]` links, and `assets/`.
- `siyuan`: SiYuan Markdown import directory, plus `knowscribe sync --to siyuan` via local Kernel HTTP API (`127.0.0.1:6806`).
- `markdown` / `yuque` / `feishu` / `github`: standard CommonMark/GFM with relative assets (`github` keeps `<img width="...">`).
- `anki`: UTF-8 `.tsv` deck with MathJax `\(...\)` and extracted concept / Wrong-vs-Right cards.
- `mindmap`: XMind/Markmap `.md` outline plus a standalone interactive `.html` viewer.
- `graph` / `canvas`: zero-LLM-cost cross-note relationship engine generating `00_Knowledge_Graph.md` (grouped Mermaid `flowchart LR` + `[[wikilinks]]`), `00_Knowledge_Graph.canvas` (Obsidian JSON Canvas 1.0 draggable whiteboard), and a zero-CDN interactive `knowledge_graph.html` (also viewable in `knowscribe serve` → **Knowledge Graph** tab).

---

## Architecture

KnowScribe is structured as a 5-layer decoupled pipeline with **local Obsidian Markdown** as the single source of truth. Upstream ingestion adapts to whether official slides or platform subtitles exist; downstream export adapts the same verified vault to any note or study app.

```mermaid
flowchart LR
    subgraph L1["1. Ingestion & Alignment"]
        A["Course Website / PDFs"] --> C["course_crawler"]
        B["YouTube / Bilibili / MP4"] --> D["media_fetcher<br/>(Subs -> Cloud ASR)"]
        B --> D2["local_asr<br/>(sherpa-onnx SenseVoice)"]
    end

    subgraph L2["2. Dual Perception"]
        C --> E["slide_processor<br/>(pypdf + pypdfium2)"]
        E --> F["alignment<br/>(Term & Topic Check)"]
        D --> F
        D2 --> G["keyframe_extractor<br/>+ visual_judge (VLM Gate)"]
        D --> G
    end

    subgraph L3["3. Domain-Guided Synthesis"]
        F --> H["insight_miner"]
        H --> I["note_writer / pipeline<br/>(2-Stage + 4 Modes)"]
        G --> I
        P["profiles/*.yaml<br/>(12 Domains)"] --> I
        M["course_memory.json<br/>+ job_state.json"] <--> I
    end

    subgraph L4["4. Quality Gate"]
        I --> Q["auditor<br/>(0 Orphans / ?t= Links / Self-Repair)"]
    end

    subgraph L5["5. Vault & Multi-App Export"]
        Q --> V["KnowledgeVault/<br/>(Obsidian Markdown)"]
        V --> X1["Notion (Bundle + API)"]
        V --> X2["Logseq / SiYuan / GFM"]
        V --> X3["Anki / Mindmap / Graph & Canvas"]
        V --> W["web.py (`knowscribe serve`)"]
    end
```

### Layer Breakdown

1. **Ingestion & Alignment (`knowscribe/ingestors/`)** — `course_crawler` discovers official PDFs and playlists; `media_fetcher` and `local_asr` handle YouTube captions, `yt-dlp` subtitles, Cloud ASR, or offline `sherpa-onnx` SenseVoiceSmall; `alignment` flags semester or topic mismatches before writing.
2. **Dual Perception (`knowscribe/perception/`)** — Slide-backed courses skip video downloads and render vector PDFs via `pypdfium2` (`slide_processor`). Real-video series sample frames around semantic timestamps with `imageio-ffmpeg` (`keyframe_extractor`), pick the sharpest candidate, and pass it through a Vision LLM gate (`visual_judge`) that rejects talking heads or blur and deletes unused files.
3. **Domain-Guided Synthesis (`knowscribe/synthesis/` + `profiles/`)** — 12 YAML profiles decouple discipline-specific visual targets and writing rules from the core engine. Stage 1 plans English headings, notation updates (`course_memory.json`), and visual timestamps; Stage 2 writes each section and formats aspect-ratio-aware tables with clickable `?t=<seconds>` links.
4. **Checkpointed Orchestrator & Quality Gate (`knowscribe/pipeline.py`, `knowscribe/quality/`)** — `knowscribe run` tracks stage progress in `job_state.json` for resumable runs, then runs `auditor` to verify zero missing embeds, zero orphan PNGs, zero CJK headings, 100% timestamp links, and zero meta-attribution filler (triggering one automatic repair pass if needed).
5. **Single Source of Truth, Knowledge Graphs & Multi-App Exporters (`knowscribe/exporters/`, `knowscribe/web.py`)** — All notes live as portable local Markdown in `KnowledgeVault/` (raw videos and exports stay strictly ignored under `data/` and `exports/`). `exporters/graph.py` indexes wikilinks, module sequences, and shared concepts into Mermaid diagrams, Obsidian `.canvas` boards, and interactive force-directed HTML graphs; a shared `export_markdown_tree` core and target registry convert notes to Notion, Logseq, SiYuan, Yuque/Feishu/GitHub, Anki TSV, and Mindmap via CLI or the stdlib Web Studio.

```text
knowscribe/
├── ingestors/     # course_crawler, media_fetcher, local_asr (sherpa-onnx), alignment
├── perception/    # slide_processor (pypdf + pypdfium2), keyframe_extractor, visual_judge (VLM gate)
├── synthesis/     # insight_miner, note_writer (2-stage + 4 modes), course_memory, topic_merger (`knowscribe merge`)
├── quality/       # auditor (`knowscribe audit`), linter (`knowscribe lint`: broken links, orphans, merge candidates)
├── exporters/     # obsidian, notion, logseq, siyuan, anki, mindmap, graph (Mermaid/Canvas/HTML), podcast, converters, registry
├── templates/     # standalone zero-build HTML templates (`studio.html`, `graph.html`)
├── pipeline.py    # standalone checkpointed single-video orchestrator (`knowscribe run`)
├── batch.py       # playlist/collection batch runner & official course orchestrator (`knowscribe run-course`)
├── paper.py       # ArXiv PDF + explainer video joint compiler (`knowscribe run-paper`)
├── diagnostics.py # `knowscribe doctor` environment check & 1-line actionable error hints
├── utils.py       # shared bundled ffmpeg, `.env`, and HTML template helpers
├── web.py         # stdlib HTTP Web Studio (`knowscribe serve`: Run Pipeline + Vault + Graph + Active-Recall Quiz + Export)
└── cli.py         # 19 CLI subcommands
```

### Synthesis Modes (`--mode`)

- `textbook` *(default)*: structured study chapters with complete derivations and sparse figures.
- `wisdom`: core thesis, counter-intuitive points, actionable takeaways, and references (for talks/podcasts).
- `wiki-ingest`: updates cross-linked concept notes and appends to `wiki_log.md`.
- `feynman`: mental models, misconception-vs-reality contrasts, and Anki-ready self-test Q&A.

### Domain Profiles (`profiles/`)

12 built-in YAML profiles control visual targets and domain writing rules without changing code:
`academic_math`, `code_engineering`, `hardware_electronics`, `fitness_biomechanics`, `medicine_clinical`, `finance_investing`, `law_jurisprudence`, `history_humanities`, `language_learning`, `music_theory`, `design_visual_arts`, `cooking_culinary`.

### Typical Cost (`knowscribe run`)

Measured from a real 16-minute no-subtitle video (`BV1ww4m1q7vU`, 6 VLM-verified frames, 5 sections): **~25k input + ~7.7k output tokens** (local offline `sherpa-onnx` ASR and `auditor` cost \$0). A 60-minute lecture typically uses **~45–55k input + ~10–14k output tokens**.

| Model Setup | 16-min Video | 60-min Lecture | Full Course (12–25 eps) |
| :--- | :---: | :---: | :---: |
| **Budget** (DeepSeek writer + Qwen-VL / SiliconFlow VLM + local ASR) | ~\$0.01 (¥0.05–0.12) | ~\$0.02–0.03 (¥0.15–0.25) | ~\$0.40–0.85 (¥3–6) |
| **Single-Key Fast** (Gemini 2.5 Flash LLM + VLM) | ~\$0.03 (free tier: \$0) | ~\$0.05 | ~\$0.60–1.10 |
| **Flagship** (GPT-4o / Claude Sonnet class) | ~\$0.15–0.20 | ~\$0.28–0.38 | ~\$4–9 |

> Tip: `.env` lets you set `LLM_MODEL` and `VLM_MODEL` independently, so you can pair a cheap vision model for frame filtering with your preferred writer model.

<details>
<summary>CLI Command Reference</summary>

```bash
# Configure LLM_API_KEY / LLM_BASE_URL / LLM_MODEL in .env (works with Gemini, DeepSeek, Qwen, OpenAI, Ollama)
cp .env.example .env

knowscribe init-vault --vault KnowledgeVault
knowscribe crawl --url "https://rail.eecs.berkeley.edu/deeprlcourse-sp26/" --out data/manifest.json
knowscribe extract-slides --pdf data/lec-4.pdf --out-json data/lec4_slides.json --render-dir KnowledgeVault/assets/lec04
knowscribe fetch-transcript --url "https://www.youtube.com/watch?v=FcpIul7rAEE" --work-dir data/lec4_audio --out-json data/lec4_transcript.json
knowscribe verify-alignment --slides-json data/lec4_slides.json --transcript-json data/lec4_transcript.json --slides-hint "deeprlcourse-sp26/lec-4.pdf"
knowscribe keyframe --video data/video.mp4 --timestamp 182 --out KnowledgeVault/assets/frame.png
knowscribe synthesize --profile profiles/academic_math.yaml --mode textbook --slides-json data/lec4_slides.json --transcript-json data/lec4_transcript.json --out KnowledgeVault/04_RL_Basics.md --memory KnowledgeVault/course_memory.json --assets-prefix assets/lec04
knowscribe export KnowledgeVault/Fitness/Tan-Chengyi-Biomechanics --to all --out exports/all
knowscribe graph KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL --canvas-prefix AI-Embodied-Intelligence/CS285-DeepRL --no-html
knowscribe sync --note KnowledgeVault/Fitness/Tan-Chengyi-Biomechanics/01_Back_Training_Mastery.md --to notion
knowscribe doctor
knowscribe lint KnowledgeVault
knowscribe run "https://www.bilibili.com/video/BV1ww4m1q7vU/" --profile profiles/fitness_biomechanics.yaml --out KnowledgeVault/07_Plateau.md --export all
knowscribe run-course "https://rail.eecs.berkeley.edu/deeprlcourse-sp26/" --profile profiles/academic_math.yaml --out-dir KnowledgeVault/CS285
knowscribe run-paper "2410.24164" --video "https://www.youtube.com/watch?v=..." --out KnowledgeVault/Pi0_Paper.md
knowscribe merge note1.md note2.md --out KnowledgeVault/Unified.md
knowscribe podcast KnowledgeVault/Fitness/Tan-Chengyi-Biomechanics --out-dir exports/podcast --lang zh
knowscribe audit KnowledgeVault/07_Plateau.md --assets-dir KnowledgeVault/assets/07_plateau --prune-orphans
knowscribe serve --vault KnowledgeVault --port 8765
```

</details>

---

## Development & License

```bash
python -m unittest discover -s tests -v
```

New domain profiles (`profiles/*.yaml`) and exporters (`knowscribe/exporters/`) are welcome; see [CONTRIBUTING.md](CONTRIBUTING.md). Released under the [MIT License](LICENSE).
