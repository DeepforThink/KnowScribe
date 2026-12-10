<div align="center">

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

Clone the repository and open [`KnowledgeVault/`](KnowledgeVault/) in Obsidian, or run `knowscribe serve` to browse and export them from a browser.

| Series | Source Type | Scale | Index |
| :--- | :--- | :--- | :--- |
| **UC Berkeley CS 185/285 (Spring 2026)** | Official PDF slides + transcripts (0 video downloads) | 25/25 lectures · 63 figures | [Overview](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/00_CS285_Course_Overview.md) · [Graph](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/00_Knowledge_Graph.md) · [Canvas](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/00_Knowledge_Graph.canvas) |
| **Haoren Songsong (好人松松)** | Bilibili 16:9 long-form (no CC subtitles; full audio + frames) | 12/12 videos (~12h) · 88 frames · 134 jump links | [Overview](KnowledgeVault/Fitness/Haoren-Songsong-Fitness/00_Haoren_Songsong_Course_Overview.md) · [Graph](KnowledgeVault/Fitness/Haoren-Songsong-Fitness/00_Knowledge_Graph.md) · [Canvas](KnowledgeVault/Fitness/Haoren-Songsong-Fitness/00_Knowledge_Graph.canvas) |
| **Tan Chengyi (谭成义)** | Bilibili 9:16 coaching (vlogs filtered, merged by topic) | 56 tutorials → 7 guides (~15h) · 84 frames · 174 jump links | [Overview](KnowledgeVault/Fitness/Tan-Chengyi-Biomechanics/00_Tan_Chengyi_Training_Overview.md) · [Graph](KnowledgeVault/Fitness/Tan-Chengyi-Biomechanics/00_Knowledge_Graph.md) · [Canvas](KnowledgeVault/Fitness/Tan-Chengyi-Biomechanics/00_Knowledge_Graph.canvas) |

### Sample Outputs from `KnowledgeVault/`

**Slide-backed university course (CS 285):**

<table>
<tr>
<td align="center" width="50%">
<img src="KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/assets/lec03/slide_18.png" alt="pi0 architecture" /><br/>
<sub><a href="KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/03_Behavioral_Cloning_Part2.md">Lecture 3</a> — π₀ VLM + Flow Matching Action Expert</sub>
</td>
<td align="center" width="50%">
<img src="KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/assets/lec04/slide_36.png" alt="RL sample efficiency" /><br/>
<sub><a href="KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/04_RL_Basics.md">Lecture 4</a> — Sample efficiency spectrum</sub>
</td>
</tr>
</table>

**16:9 no-subtitle anatomy and nutrition series (Haoren Songsong):**

<table>
<tr>
<td align="center" width="33%">
<img src="KnowledgeVault/Fitness/Haoren-Songsong-Fitness/assets/ep10/cable_vs_db_moment_arm.png" alt="Cable vs DB moment arm" /><br/>
<sub><a href="KnowledgeVault/Fitness/Haoren-Songsong-Fitness/10_Anatomy_Ep3_Shoulder_Training.md">Ep 10</a> · <a href="https://www.bilibili.com/video/BV167LAzaE14/?t=2032">33:52</a> Cable vs. DB moment arm</sub>
</td>
<td align="center" width="33%">
<img src="KnowledgeVault/Fitness/Haoren-Songsong-Fitness/assets/ep12/elbow_angle_torque_curve.png" alt="Elbow torque curve" /><br/>
<sub><a href="KnowledgeVault/Fitness/Haoren-Songsong-Fitness/12_Anatomy_Ep5_Arms_and_Abs.md">Ep 12</a> · <a href="https://www.bilibili.com/video/BV1X1Lj66ENe/?t=2560">42:40</a> Joint-angle vs. torque curve</sub>
</td>
<td align="center" width="33%">
<img src="KnowledgeVault/Fitness/Haoren-Songsong-Fitness/assets/ep05/02_macro_quota_table.png" alt="Macro quota table" /><br/>
<sub><a href="KnowledgeVault/Fitness/Haoren-Songsong-Fitness/05_Beginner_Nutrition_Complete_Handbook.md">Ep 05</a> · <a href="https://www.bilibili.com/video/BV1yX4y1q7LP/?t=6564">1:49:24</a> Bulk/cut macro table</sub>
</td>
</tr>
</table>

**9:16 real-gym form comparisons (Tan Chengyi):**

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
<img src="KnowledgeVault/Fitness/Tan-Chengyi-Biomechanics/assets/ch02_chest/pecdeck_wrong_elbow_bend.png" width="200" alt="Wrong pec deck" /><br/>
<sub>❌ <a href="https://www.bilibili.com/video/BV1PcNQ6AE3f/?t=415">06:55</a> Collapsing elbow angle</sub>
</td>
<td align="center" width="25%">
<img src="KnowledgeVault/Fitness/Tan-Chengyi-Biomechanics/assets/ch02_chest/pecdeck_right_form.png" width="200" alt="Right pec deck" /><br/>
<sub>✅ <a href="https://www.bilibili.com/video/BV1PcNQ6AE3f/?t=335">05:35</a> Locked angle, elbow pits forward</sub>
</td>
</tr>
</table>

<details>
<summary>All 44 notes in this repository</summary>

- **CS 285 (25/25)**: [Overview](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/00_CS285_Course_Overview.md) · [01](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/01_Introduction.md) [02](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/02_Behavioral_Cloning_Part1.md) [03](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/03_Behavioral_Cloning_Part2.md) [04](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/04_RL_Basics.md) [05](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/05_Policy_Gradients.md) [06](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/06_Actor_Critic.md) [07](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/07_Value_Based_RL.md) [08](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/08_Q_Learning_in_Practice.md) [09](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/09_Off_Policy_Policy_Gradients.md) [10](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/10_Advanced_Policy_Gradients_TRPO_PPO.md) [11](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/11_Variational_Inference.md) [12](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/12_Variational_Inference_in_RL.md) [13](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/13_Control_as_Inference.md) [14](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/14_LLM_RL.md) [15](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/15_Model_Based_RL_Part1.md) [16](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/16_Model_Based_RL_Part2.md) [17](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/17_Offline_RL_Part1.md) [18](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/18_Offline_RL_Part2.md) [19](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/19_Exploration.md) [20](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/20_RL_Theory.md) [21](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/21_Midterm_Review_Part1.md) [22](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/22_Midterm_Review_Part2.md) [23](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/23_Advanced_Exploration_and_Skills.md) [24](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/24_Multi_Task_and_Hierarchical_RL.md) [25](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/25_Challenges_and_Open_Problems.md)
- **Haoren Songsong (12/12)**: [Overview](KnowledgeVault/Fitness/Haoren-Songsong-Fitness/00_Haoren_Songsong_Course_Overview.md) · [01](KnowledgeVault/Fitness/Haoren-Songsong-Fitness/01_Training_Overview_Split_Selection_Loading.md) [02](KnowledgeVault/Fitness/Haoren-Songsong-Fitness/02_Beginner_Training_Complete_Handbook.md) [03](KnowledgeVault/Fitness/Haoren-Songsong-Fitness/03_Lifestyle_Diet_and_Training_Toolkit.md) [04](KnowledgeVault/Fitness/Haoren-Songsong-Fitness/04_Beginner_Fat_Loss_Complete_Handbook.md) [05](KnowledgeVault/Fitness/Haoren-Songsong-Fitness/05_Beginner_Nutrition_Complete_Handbook.md) [06](KnowledgeVault/Fitness/Haoren-Songsong-Fitness/06_Lifestyle_Fat_Loss_Canteen_and_Takeout.md) [07](KnowledgeVault/Fitness/Haoren-Songsong-Fitness/07_Fat_Loss_Plateau_9_Root_Causes.md) [08](KnowledgeVault/Fitness/Haoren-Songsong-Fitness/08_Anatomy_Ep1_Joint_Mechanics.md) [09](KnowledgeVault/Fitness/Haoren-Songsong-Fitness/09_Anatomy_Ep2_Chest_Training.md) [10](KnowledgeVault/Fitness/Haoren-Songsong-Fitness/10_Anatomy_Ep3_Shoulder_Training.md) [11](KnowledgeVault/Fitness/Haoren-Songsong-Fitness/11_Anatomy_Ep4_Back_Training.md) [12](KnowledgeVault/Fitness/Haoren-Songsong-Fitness/12_Anatomy_Ep5_Arms_and_Abs.md)
- **Tan Chengyi (56 → 7 guides)**: [Overview](KnowledgeVault/Fitness/Tan-Chengyi-Biomechanics/00_Tan_Chengyi_Training_Overview.md) · [01 Back](KnowledgeVault/Fitness/Tan-Chengyi-Biomechanics/01_Back_Training_Mastery.md) · [02 Chest](KnowledgeVault/Fitness/Tan-Chengyi-Biomechanics/02_Chest_Training_Mastery.md) · [03 Shoulder](KnowledgeVault/Fitness/Tan-Chengyi-Biomechanics/03_Shoulder_Training_Mastery.md) · [04 Legs](KnowledgeVault/Fitness/Tan-Chengyi-Biomechanics/04_Legs_and_Glutes_Mastery.md) · [05 Arms & Abs](KnowledgeVault/Fitness/Tan-Chengyi-Biomechanics/05_Arms_and_Abs_Mastery.md) · [06 Rehab](KnowledgeVault/Fitness/Tan-Chengyi-Biomechanics/06_Joint_Rehab_Posture_and_Recovery.md) · [07 Splits](KnowledgeVault/Fitness/Tan-Chengyi-Biomechanics/07_Training_Splits_and_Programming_Logic.md)

</details>

---

## Quick Start & Deployment

Pure Python 3.10+ (`pypdfium2` and `imageio-ffmpeg` bundle their own binaries — no Homebrew, Poppler, or Node required).

### Local Install + Web Studio

```bash
git clone https://github.com/DeepforThink/KnowScribe.git
cd KnowScribe
bash scripts/install.sh

# Open local Web Studio at http://127.0.0.1:8765 (browse notes, inspect profiles, export ZIPs)
source .venv/bin/activate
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

### Standalone One-Command CLI (`knowscribe run`, No Agent Needed)

Install with optional offline ASR (`sherpa-onnx` + `SenseVoiceSmall` int8, runs locally without a cloud Whisper key) and run any Bilibili or YouTube video end-to-end:

```bash
pip install -e ".[asr]"
cp .env.example .env   # set LLM_API_KEY, LLM_BASE_URL, LLM_MODEL (plus optional VLM_MODEL)

knowscribe run "https://www.bilibili.com/video/BV1ww4m1q7vU/" \
  --profile profiles/fitness_biomechanics.yaml \
  --out KnowledgeVault/Fitness/07_Plateau.md \
  --export all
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
├── synthesis/     # insight_miner, note_writer (2-stage writer + 4 modes), course_memory
├── quality/       # auditor (`knowscribe audit`: CJK headings, orphans, ?t= links, slop check)
├── exporters/     # obsidian, notion, logseq, siyuan, anki, mindmap, graph (Mermaid/Canvas/HTML), converters, registry
├── pipeline.py    # standalone checkpointed orchestrator (`knowscribe run`)
├── web.py         # stdlib HTTP Web Studio (`knowscribe serve`, Vault + Graph + Export)
└── cli.py         # 13 CLI subcommands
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
knowscribe run "https://www.bilibili.com/video/BV1ww4m1q7vU/" --profile profiles/fitness_biomechanics.yaml --out KnowledgeVault/07_Plateau.md --export all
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
