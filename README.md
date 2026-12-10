<div align="center">

# KnowScribe

### Turn Video Courses & Coaching Series into Textbook-Grade Knowledge Bases — Exportable to Any Note App

<p align="center">
  <strong>English</strong> | <a href="README.zh-CN.md">简体中文</a>
</p>

<p align="center">
  <a href="https://github.com/DeepforThink/KnowScribe/stargazers"><img src="https://img.shields.io/github/stars/DeepforThink/KnowScribe?style=flat-square&color=f59e0b" alt="GitHub Stars"></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/DeepforThink/KnowScribe?style=flat-square&color=3b82f6" alt="MIT License"></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776ab?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/Exporters-Obsidian%20%7C%20Notion%20%7C%20Logseq%20%7C%20SiYuan%20%7C%20Anki%20%7C%20Mindmap-7c3aed?style=flat-square" alt="Multi-App Exporters">
  <img src="https://img.shields.io/badge/Live%20Showcases-93%20Videos%20%7C%20235%20Verified%20Visuals-10b981?style=flat-square" alt="Live Showcases">
  <img src="https://img.shields.io/badge/Agent%20Skill-Antigravity%20%7C%20Claude%20Code%20%7C%20Cursor-0ea5e9?style=flat-square" alt="Agent Skill Ready">
</p>

<p align="center">
  <em>Not another "TL;DR" video summarizer.</em><br/>
  <strong>KnowScribe</strong> is a local-first, multimodal, anti-AI-slop <strong>Course-to-Textbook</strong> engine that fuses official slides, 100% spoken audio, sharpness-filtered video keyframes, and clickable <code>?t=sec</code> deep links — authored natively in Markdown and exported in 1 command to <strong>Obsidian, Notion, Logseq, SiYuan, Yuque, Feishu, Anki &amp; Mindmap</strong>.
</p>

<p align="center">
  <a href="#-live-showcases-included-93-videos--235-verified-visuals">Live Showcases</a> •
  <a href="#-why-knowscribe">Why KnowScribe</a> •
  <a href="#-multi-app-ecosystem--exporters">Multi-App Exporters</a> •
  <a href="#-plug-and-play-for-ai-coding-agents">Agent Skill</a> •
  <a href="#-architecture">Architecture</a> •
  <a href="#-quick-start">Quick Start</a> •
  <a href="#-roadmap">Roadmap</a>
</p>

</div>

---

## 📚 Live Showcases Included (93 Videos · 235 Verified Visuals)

Clone this repo and open [`KnowledgeVault/`](KnowledgeVault/) directly in **Obsidian** (*Open folder as vault*) — or convert any showcase into **Notion / Logseq / SiYuan / Anki / Mindmap** with one `knowscribe export` command!

| Showcase | Domain & Video Type | Scale Included | Highlights | Entry Point |
| :--- | :--- | :--- | :--- | :--- |
| **1. UC Berkeley CS 185/285 (Spring 2026)** | Academic Deep RL (Slide-backed university course, **0 video download**) | **25 / 25 lectures** · 748 official PDF slide pages · 63 cropped vector diagrams | Full zero-skip derivations (Flow Matching, $\pi_0$, PPO, Control as Inference, GRPO/DPO, CQL/IQL, RL Theory), live Q&A, unified notation | [00_CS285_Course_Overview.md](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/00_CS285_Course_Overview.md) |
| **2. Haoren Songsong (好人松松)** | Evidence-Based Fitness, Nutrition & 3D Anatomy (16:9 Bilibili long-form, **no CC subtitles**) | **12 / 12 videos** (~12h 10m, 100% audio listened) · 88 verified frames · 134 `[▶ MM:SS]` jump links | Complete 3-module curriculum (Training Splits, Fat Loss & Canteen/Takeout Nutrition, 5-Ep Anatomy Masterclass with moment-arm & torque curves) | [00_Haoren_Songsong_Course_Overview.md](KnowledgeVault/Fitness/Haoren-Songsong-Fitness/00_Haoren_Songsong_Course_Overview.md) |
| **3. Tan Chengyi (谭成义)** | Natural Bodybuilding Biomechanics & Joint Rehab (9:16 real-gym Bilibili, **multi-video deduplication**) | **56 core tutorials** distilled into **7 topic handbooks** (~15h) · 84 verified frames · 174 `[▶ MM:SS]` jump links | Strict vlog filtering (124 vlogs excluded), cross-video deduplication by body part (Back/Chest/Shoulder/Legs/Arms&Abs/Rehab/Splits), Wrong vs. Right frames | [00_Tan_Chengyi_Training_Overview.md](KnowledgeVault/Fitness/Tan-Chengyi-Biomechanics/00_Tan_Chengyi_Training_Overview.md) |

### 🖼️ Visual Quality Gallery (Real Unedited Outputs from `KnowledgeVault/`)

#### 1) Slide-Backed University Course — UC Berkeley CS 285 (Spring 2026)
<table>
<tr>
<td align="center" width="50%">
<img src="KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/assets/lec03/slide_18.png" alt="pi0 Architecture" /><br/>
<sub><a href="KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/03_Behavioral_Cloning_Part2.md">Lecture 3</a>: π₀ Pre-trained VLM + Flow Matching Action Expert</sub>
</td>
<td align="center" width="50%">
<img src="KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/assets/lec04/slide_36.png" alt="RL Sample Efficiency Spectrum" /><br/>
<sub><a href="KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/04_RL_Basics.md">Lecture 4</a>: Off-Policy vs. On-Policy Sample Efficiency Spectrum</sub>
</td>
</tr>
</table>

#### 2) 16:9 Long-Form Anatomy & Nutrition — Haoren Songsong (12/12 Complete)
<table>
<tr>
<td align="center" width="33%">
<img src="KnowledgeVault/Fitness/Haoren-Songsong-Fitness/assets/ep10/cable_vs_db_moment_arm.png" alt="Cable vs Dumbbell Moment Arm" /><br/>
<sub><a href="KnowledgeVault/Fitness/Haoren-Songsong-Fitness/10_Anatomy_Ep3_Shoulder_Training.md">Ep 10 Shoulder</a> · <a href="https://www.bilibili.com/video/BV167LAzaE14/?t=2032">▶ 33:52</a> Cable vs. DB Moment Arm</sub>
</td>
<td align="center" width="33%">
<img src="KnowledgeVault/Fitness/Haoren-Songsong-Fitness/assets/ep12/elbow_angle_torque_curve.png" alt="Joint Angle vs Torque Curve" /><br/>
<sub><a href="KnowledgeVault/Fitness/Haoren-Songsong-Fitness/12_Anatomy_Ep5_Arms_and_Abs.md">Ep 12 Arms &amp; Abs</a> · <a href="https://www.bilibili.com/video/BV1X1Lj66ENe/?t=2560">▶ 42:40</a> Joint-Angle vs. Muscle Torque</sub>
</td>
<td align="center" width="33%">
<img src="KnowledgeVault/Fitness/Haoren-Songsong-Fitness/assets/ep05/02_macro_quota_table.png" alt="Empirical Macro Quota Table" /><br/>
<sub><a href="KnowledgeVault/Fitness/Haoren-Songsong-Fitness/05_Beginner_Nutrition_Complete_Handbook.md">Ep 05 Nutrition</a> · <a href="https://www.bilibili.com/video/BV1yX4y1q7LP/?t=6564">▶ 1:49:24</a> Empirical Bulk/Cut Macro Matrix</sub>
</td>
</tr>
</table>

#### 3) 9:16 Real-Gym Wrong vs. Right Comparisons — Tan Chengyi (56 Core Videos → 7 Handbooks)
<table>
<tr>
<td align="center" width="25%">
<img src="KnowledgeVault/Fitness/Tan-Chengyi-Biomechanics/assets/lat_pulldown/wide_wrong_trap_compensation.png" width="200" alt="Wrong Wide Pulldown" /><br/>
<sub>❌ <a href="https://www.bilibili.com/video/BV14QKF6FEkP/?t=182">▶ 03:02</a> Over-pulling → shoulder roll &amp; upper-trap takeover</sub>
</td>
<td align="center" width="25%">
<img src="KnowledgeVault/Fitness/Tan-Chengyi-Biomechanics/assets/lat_pulldown/wide_right_bottom_chin.png" width="200" alt="Right Wide Pulldown" /><br/>
<sub>✅ <a href="https://www.bilibili.com/video/BV14QKF6FEkP/?t=382">▶ 06:22</a> Chin/mouth depth → clean outer-lat firing</sub>
</td>
<td align="center" width="25%">
<img src="KnowledgeVault/Fitness/Tan-Chengyi-Biomechanics/assets/ch02_chest/pecdeck_wrong_elbow_bend.png" width="200" alt="Wrong Pec Deck" /><br/>
<sub>❌ <a href="https://www.bilibili.com/video/BV1PcNQ6AE3f/?t=415">▶ 06:55</a> Collapsing elbow angle turns fly into sloppy press</sub>
</td>
<td align="center" width="25%">
<img src="KnowledgeVault/Fitness/Tan-Chengyi-Biomechanics/assets/ch02_chest/pecdeck_right_form.png" width="200" alt="Right Pec Deck" /><br/>
<sub>✅ <a href="https://www.bilibili.com/video/BV1PcNQ6AE3f/?t=335">▶ 05:35</a> Locked elbow angle + elbow pits forward</sub>
</td>
</tr>
</table>

<details>
<summary>📖 Browse All 44 Generated Notes Inside This Repo</summary>

- **UC Berkeley CS 285 (25/25)**: [Overview](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/00_CS285_Course_Overview.md) · [01](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/01_Introduction.md) [02](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/02_Behavioral_Cloning_Part1.md) [03](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/03_Behavioral_Cloning_Part2.md) [04](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/04_RL_Basics.md) [05](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/05_Policy_Gradients.md) [06](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/06_Actor_Critic.md) [07](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/07_Value_Based_RL.md) [08](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/08_Q_Learning_in_Practice.md) [09](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/09_Off_Policy_Policy_Gradients.md) [10](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/10_Advanced_Policy_Gradients_TRPO_PPO.md) [11](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/11_Variational_Inference.md) [12](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/12_Variational_Inference_in_RL.md) [13](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/13_Control_as_Inference.md) [14](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/14_LLM_RL.md) [15](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/15_Model_Based_RL_Part1.md) [16](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/16_Model_Based_RL_Part2.md) [17](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/17_Offline_RL_Part1.md) [18](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/18_Offline_RL_Part2.md) [19](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/19_Exploration.md) [20](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/20_RL_Theory.md) [21](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/21_Midterm_Review_Part1.md) [22](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/22_Midterm_Review_Part2.md) [23](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/23_Advanced_Exploration_and_Skills.md) [24](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/24_Multi_Task_and_Hierarchical_RL.md) [25](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/25_Challenges_and_Open_Problems.md)
- **Haoren Songsong (12/12)**: [Overview](KnowledgeVault/Fitness/Haoren-Songsong-Fitness/00_Haoren_Songsong_Course_Overview.md) · [01 Splits](KnowledgeVault/Fitness/Haoren-Songsong-Fitness/01_Training_Overview_Split_Selection_Loading.md) · [02 Training](KnowledgeVault/Fitness/Haoren-Songsong-Fitness/02_Beginner_Training_Complete_Handbook.md) · [03 Excel Toolkit](KnowledgeVault/Fitness/Haoren-Songsong-Fitness/03_Lifestyle_Diet_and_Training_Toolkit.md) · [04 Fat Loss](KnowledgeVault/Fitness/Haoren-Songsong-Fitness/04_Beginner_Fat_Loss_Complete_Handbook.md) · [05 Nutrition](KnowledgeVault/Fitness/Haoren-Songsong-Fitness/05_Beginner_Nutrition_Complete_Handbook.md) · [06 Canteen & Takeout](KnowledgeVault/Fitness/Haoren-Songsong-Fitness/06_Lifestyle_Fat_Loss_Canteen_and_Takeout.md) · [07 Plateau 9 Causes](KnowledgeVault/Fitness/Haoren-Songsong-Fitness/07_Fat_Loss_Plateau_9_Root_Causes.md) · [08 Joint Mechanics](KnowledgeVault/Fitness/Haoren-Songsong-Fitness/08_Anatomy_Ep1_Joint_Mechanics.md) · [09 Chest](KnowledgeVault/Fitness/Haoren-Songsong-Fitness/09_Anatomy_Ep2_Chest_Training.md) · [10 Shoulder](KnowledgeVault/Fitness/Haoren-Songsong-Fitness/10_Anatomy_Ep3_Shoulder_Training.md) · [11 Back](KnowledgeVault/Fitness/Haoren-Songsong-Fitness/11_Anatomy_Ep4_Back_Training.md) · [12 Arms & Abs](KnowledgeVault/Fitness/Haoren-Songsong-Fitness/12_Anatomy_Ep5_Arms_and_Abs.md)
- **Tan Chengyi (56 Videos → 7 Handbooks)**: [Overview](KnowledgeVault/Fitness/Tan-Chengyi-Biomechanics/00_Tan_Chengyi_Training_Overview.md) · [01 Back](KnowledgeVault/Fitness/Tan-Chengyi-Biomechanics/01_Back_Training_Mastery.md) · [02 Chest](KnowledgeVault/Fitness/Tan-Chengyi-Biomechanics/02_Chest_Training_Mastery.md) · [03 Shoulder](KnowledgeVault/Fitness/Tan-Chengyi-Biomechanics/03_Shoulder_Training_Mastery.md) · [04 Legs & Glutes](KnowledgeVault/Fitness/Tan-Chengyi-Biomechanics/04_Legs_and_Glutes_Mastery.md) · [05 Arms & Abs](KnowledgeVault/Fitness/Tan-Chengyi-Biomechanics/05_Arms_and_Abs_Mastery.md) · [06 Joint Rehab & Posture](KnowledgeVault/Fitness/Tan-Chengyi-Biomechanics/06_Joint_Rehab_Posture_and_Recovery.md) · [07 Splits & Logic](KnowledgeVault/Fitness/Tan-Chengyi-Biomechanics/07_Training_Splits_and_Programming_Logic.md)

</details>

---

## 💡 Why KnowScribe?

Most AI video summarizers optimize for **speed** (*"give me a 3-bullet TL;DR so I can skip watching"*). That fails catastrophically for genuine mastery—destroying derivations, subtle caveats, real-world form demonstrations, and live classroom intuition.

| Dimension | Generic AI Video Summarizers | **KnowScribe** |
| :--- | :--- | :--- |
| **Core Goal** | Quick TL;DR ("skip the video") | **Deep Mastery ("build a personal textbook")** |
| **Two Adaptive Pipelines** | One-size-fits-all subtitle dump | **Slide-Backed Mode** (0 video download, vector PDF rendering) **+ Real-Video Mode** (100% audio + sharpness-selected keyframes) |
| **Version Alignment** | Blindly summarizes whatever link is pasted | **Built-in `verify-alignment`**: catches semester/edition mismatches (*Spring 2026 slides vs. Fall 2023 video*) |
| **Visual Traceability** | Random unverified screenshots | Visually verified diagrams & **Wrong vs. Right** pairs, **every photo linked to exact video second (`[▶ MM:SS](...?t=sec)`)** |
| **Writing Style** | Robotic AI slop (*"In this video, the creator emphasizes..."*) | **Direct Subject-Matter Prose**: zero repetitive speaker-attribution fluff, natural human cadence |
| **Multi-Video Channels** | 50 repetitive isolated summaries | **Cross-Video Deduplication**: merges overlapping videos into cohesive Topic-Mastery Handbooks |
| **App Lock-In** | Trapped in a SaaS web viewer | **Local-First Markdown + 1-Command Export** to Obsidian, Notion, Logseq, SiYuan, Yuque, Feishu, Anki & Mindmap |

---

## 🔌 Multi-App Ecosystem & Exporters

KnowScribe authors notes in clean, local-first Obsidian Markdown — then **exports to virtually any knowledge management, study, or mind-mapping app with one command** (`knowscribe export` / `knowscribe sync`):

| Target App / Ecosystem | CLI Target (`--to`) | Integration Mode | What Gets Automatically Converted |
| :--- | :---: | :--- | :--- |
| **Obsidian** | Native (`init-vault`) | Ready-to-open local Vault | `![[assets/...\|width]]`, `[[wikilinks]]`, Callouts, Mermaid, LaTeX, `.obsidian/app.json` |
| **Notion** | `notion` | Offline Import Bundle **+ Direct REST API (`knowscribe sync`)** | Relative `![](assets/...)`, clean callout blockquotes, metadata strip; optional Notion API block push (`heading`, `equation`, `code/mermaid`, links) |
| **Logseq** | `logseq` | Ready-to-open Graph (`pages/` + `assets/`) | YAML → `key:: value` properties, Markdown sections → indented outliner blocks, `![](../assets/...)`, `[[Page]]` links |
| **SiYuan Note (思源笔记)** | `siyuan` | Offline Import Package **+ Local Kernel HTTP API (`knowscribe sync`)** | Standard relative `assets/` package (`导入 -> Markdown 目录`), or instant push via `http://127.0.0.1:6806/api/filetree/createDocWithMd` |
| **Yuque (语雀) / Feishu (飞书) / Typora / Joplin / GitHub** | `markdown` / `yuque` / `feishu` / `github` | Portable CommonMark / GFM Bundle | Clean relative images (or `<img width="...">` for GitHub), relative `.md` links, portable callouts, preserved `[▶ MM:SS]` deep links |
| **Anki** | `anki` | UTF-8 `.tsv` Spaced-Repetition Deck (`File → Import`) | Auto-extracts concept cards & ❌/✅ Wrong-vs-Right diagnostic cards with Anki MathJax `\(...\)` & tags |
| **XMind / Markmap** | `mindmap` | Outline `.md` **+ Standalone Interactive `.html`** | Hierarchical topic tree importable into XMind / Markmap + zero-install browser interactive mind map |

```bash
# Export any showcase or your own vault to Notion, Logseq, SiYuan, Yuque/Feishu, Anki, or Mindmap:
knowscribe export KnowledgeVault/Fitness/Tan-Chengyi-Biomechanics --to notion --out exports/notion
knowscribe export KnowledgeVault/Fitness/Haoren-Songsong-Fitness --to logseq --out exports/logseq
knowscribe export KnowledgeVault/Fitness/Haoren-Songsong-Fitness --to siyuan --out exports/siyuan
knowscribe export KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL --to anki --out exports/anki
knowscribe export KnowledgeVault/Fitness/Tan-Chengyi-Biomechanics --to mindmap --out exports/mindmap

# Or export ALL 6 formats in one shot:
knowscribe export KnowledgeVault/Fitness/Tan-Chengyi-Biomechanics --to all --out exports/all

# Optional: push directly to Notion API or local SiYuan Note (configure .env first)
knowscribe sync --note KnowledgeVault/Fitness/Tan-Chengyi-Biomechanics/01_Back_Training_Mastery.md --to notion
knowscribe sync --note KnowledgeVault/Fitness/Tan-Chengyi-Biomechanics/01_Back_Training_Mastery.md --to siyuan
```

---

## 🤖 Plug-and-Play for AI Coding Agents

Want to run the exact same **100%-audio + keyframe-verified + anti-AI-slop** workflow directly inside **Antigravity, Claude Code, Cursor, Codex, or Windsurf**?

KnowScribe ships with a ready-to-use Agent Skill at [`skills/knowscribe/SKILL.md`](skills/knowscribe/SKILL.md):
- **Antigravity**: Copy `skills/knowscribe/` into `~/.gemini/antigravity/skills/knowscribe/` (or your workspace `.agent/skills/`).
- **Claude Code / Cursor / Codex**: Drop `skills/knowscribe/SKILL.md` into your skills/rules directory and point your agent to any course URL, YouTube playlist, or Bilibili channel.

---

## 🏗 Architecture

```mermaid
flowchart LR
    subgraph Ingest["1. Resource-First Ingestion"]
        A["Course Website / Syllabus"] --> C["course_crawler.py"]
        B["YouTube / Bilibili / Local Video"] --> D["media_fetcher.py<br/>(3-Tier Audio/Sub Fallback)"]
    end

    subgraph Percept["2. Multimodal Perception & Alignment"]
        C --> E["slide_processor.py<br/>(PDF Text + High-DPI PNG)"]
        D --> F["alignment.py<br/>(Term & Keyword Check)"]
        E --> F
        B --> G["keyframe_extractor.py<br/>(Sharpness-Filtered Frames)"]
    end

    subgraph Synth["3. Human-Flow Synthesis"]
        F --> H["insight_miner.py<br/>(Analogies & Q&A)"]
        H --> I["note_writer.py<br/>(Anti-Slop + ?t=sec Links)"]
        G --> I
        P["profiles/*.yaml<br/>(Domain Expert Rules)"] --> I
        M["course_memory.json<br/>(Notation & Concept Graph)"] <--> I
    end

    subgraph Export["4. Universal Multi-App Exporters"]
        I --> V["Obsidian Vault<br/>(Canonical Source)"]
        V --> E1["Notion (Bundle + API)"]
        V --> E2["Logseq Graph"]
        V --> E3["SiYuan (Pkg + HTTP API)"]
        V --> E4["Yuque / Feishu / GFM"]
        V --> E5["Anki TSV & Mindmap"]
    end
```

### Repository Structure

```text
KnowScribe/
├── knowscribe/
│   ├── cli.py                        # Unified CLI (9 subcommands)
│   ├── ingestors/                    # course_crawler, media_fetcher, alignment
│   ├── perception/                   # slide_processor (pypdfium2), keyframe_extractor (imageio-ffmpeg)
│   ├── synthesis/                    # insight_miner, note_writer, course_memory
│   └── exporters/                    # obsidian, notion, logseq, siyuan, anki, mindmap, markdown_standard, registry
├── profiles/                         # 5 pluggable YAML Domain Profiles (academic, code, fitness, finance, music)
├── skills/knowscribe/SKILL.md        # Plug-and-play AI Coding Agent Skill
├── KnowledgeVault/                   # 3 Full Production Showcases (CS 285 · Haoren Songsong · Tan Chengyi)
└── tests/                            # Automated unit tests
```

---

## 🧩 Domain Profiles

Different disciplines have completely different **essences** and **visual anchors**. Drop a YAML file into [`profiles/`](profiles/) to adapt KnowScribe without touching code:

| Profile | Target Domain | Visual Focus | What It Refuses to Skip |
| :--- | :--- | :--- | :--- |
| [`academic_math.yaml`](profiles/academic_math.yaml) | AI / Embodied RL / Math | Diagrams, proofs, architectures | Zero-skip derivations, notation consistency, subtle assumptions |
| [`code_engineering.yaml`](profiles/code_engineering.yaml) | Codebases & Systems | Architecture, tensor shapes, debug logs | Abstraction boundaries, CLI flags, edge cases, exact shapes |
| [`fitness_biomechanics.yaml`](profiles/fitness_biomechanics.yaml) | Strength, Anatomy & Rehab | 3D anatomy, torque curves, **Wrong vs. Right frames + `?t=sec` links** | Moment arms, coaching cues, compensation mechanics, zero speaker-attribution slop |
| [`finance_investing.yaml`](profiles/finance_investing.yaml) | Markets, Macro & Valuation | K-line structures, financial tables, curves | Causal transmission chains, `[Fact]` vs `[Opinion]`, invalidation bounds |
| [`music_theory.yaml`](profiles/music_theory.yaml) | Harmony & Ear Training | Staff notation, keyboard/fretboard, circle of 5ths | Dual Roman numeral + pitch spellings, voice-leading, ear tension/resolution |

---

## 🚀 Quick Start

Zero Docker, zero Homebrew, zero Poppler required — pure Python 3.10+ with bundled `pypdfium2` and `imageio-ffmpeg`.

### 1. Install

```bash
git clone https://github.com/DeepforThink/KnowScribe.git
cd KnowScribe

python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

### 2. Configure `.env` (Optional for Synthesis / Direct API Sync)

```bash
cp .env.example .env
```

Works with any OpenAI-compatible provider (**Google Gemini**, **DeepSeek**, **Qwen DashScope**, **OpenAI**, or **100% Free Local Ollama**), plus optional `NOTION_TOKEN` / `SIYUAN_API_TOKEN` for direct API sync.

### 3. Run End-to-End or Export Immediately

```bash
# Instant test: export included Tan Chengyi showcase to Notion, Logseq, SiYuan, Anki & Mindmap!
knowscribe export KnowledgeVault/Fitness/Tan-Chengyi-Biomechanics --to all --out ./exports/tan_demo

# Or run the full course pipeline on any university course:
knowscribe crawl --url "https://rail.eecs.berkeley.edu/deeprlcourse-sp26/" --out data/manifest.json
knowscribe extract-slides --pdf data/lec-4.pdf --out-json data/lec4_slides.json --render-dir KnowledgeVault/assets/lec04
knowscribe fetch-transcript --url "https://www.youtube.com/watch?v=FcpIul7rAEE" --work-dir data/lec4_audio --out-json data/lec4_transcript.json
knowscribe verify-alignment --slides-json data/lec4_slides.json --transcript-json data/lec4_transcript.json --slides-hint "deeprlcourse-sp26/lec-4.pdf"
knowscribe synthesize --profile profiles/academic_math.yaml --slides-json data/lec4_slides.json --transcript-json data/lec4_transcript.json --out KnowledgeVault/04_RL_Basics.md --memory KnowledgeVault/course_memory.json --assets-prefix assets/lec04
```

<details>
<summary>📋 Full CLI Command Reference (9 Subcommands)</summary>

| Command | Purpose |
| :--- | :--- |
| `knowscribe init-vault --vault <dir>` | Create a pre-configured Obsidian Vault with English domain folders |
| `knowscribe crawl --url <url> --out <json>` | Scrape official course website for slides, sections, homeworks & videos |
| `knowscribe extract-slides --pdf <pdf> --out-json <json> --render-dir <dir>` | Extract PDF text + render crisp PNGs (`pypdfium2`) |
| `knowscribe fetch-transcript --url <url> --work-dir <dir> --out-json <json>` | 3-Tier transcript & audio-ASR fetcher (supports `--cookies-from-browser`) |
| `knowscribe verify-alignment --slides-json <json> --transcript-json <json>` | Check semester/edition consistency & keyword overlap before synthesis |
| `knowscribe keyframe --video <mp4> --timestamp <sec> --out <png>` | Extract sharpest non-blurred frame around a semantic demonstration moment |
| `knowscribe synthesize --profile <yaml> ...` | Run two-stage human-flow writer + update `course_memory.json` |
| `knowscribe export <source> --to <target> --out <dir>` | Export notes/vault to `notion`, `logseq`, `siyuan`, `anki`, `mindmap`, `markdown`/`yuque`/`feishu`/`github`, or `all` |
| `knowscribe sync --note <md> --to <notion\|siyuan>` | Push a note directly via Notion REST API or local SiYuan Kernel HTTP API |

</details>

### 4. Run Tests

```bash
python -m unittest discover -s tests -v
```

---

## 🗺 Roadmap

- [x] **v0.1.0** — Core modular pipeline (`crawl`, `extract-slides`, 3-tier `fetch-transcript`, `verify-alignment`, `keyframe`, 2-stage human-flow `synthesize`, `course_memory`) + 5 Domain Profiles
- [x] **v0.2.0** — **Full Production Showcases** (CS 285 25/25 lectures, Haoren Songsong 12/12 videos, Tan Chengyi 56 core videos → 7 handbooks) + **Multi-App Exporter Hub** (Obsidian, Notion, Logseq, SiYuan, Yuque/Feishu/GFM, Anki TSV, XMind/Markmap) + Clickable `?t=sec` video jump links + Plug-and-play `SKILL.md` for AI Coding Agents
- [ ] **v0.3.0** — Automated multimodal VLM vision-loop CLI (feed rendered formulas & fitness form frames directly into Vision LLMs in batch mode) + MCP Server wrapper
- [ ] **v0.4.0** — Lightweight local Web UI (pick profile & target app, paste course/channel URL, watch progress & preview diffs)
- [ ] **Community Showcases** — Finance K-line causal breakdowns & Music Theory sheet-music notes (PRs welcome!)

---

## 🤝 Contributing & Acknowledgements

- Inspired by the clarity and pedagogical rigor of [Hidden-Hyperparameter/RL-notes](https://github.com/Hidden-Hyperparameter/RL-notes) and UC Berkeley CS 185/285 taught by Prof. Sergey Levine.
- Contributions—new **Domain Profiles (`profiles/*.yaml`)**, new **Note-App Exporters (`knowscribe/exporters/`)**, and multi-domain showcases—are warmly welcome! See [CONTRIBUTING.md](CONTRIBUTING.md).

## 📄 License

Released under the [MIT License](LICENSE). If KnowScribe helps you genuinely master a tough course or build your personal knowledge base, consider giving it a ⭐!
