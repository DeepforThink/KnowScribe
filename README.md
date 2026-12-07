<div align="center">

# KnowScribe

### Turn Video Courses & Coaching Series into Textbook-Grade Obsidian Knowledge Bases

<p align="center">
  <strong>English</strong> | <a href="README.zh-CN.md">简体中文</a>
</p>

<p align="center">
  <a href="https://github.com/DeepforThink/KnowScribe/stargazers"><img src="https://img.shields.io/github/stars/DeepforThink/KnowScribe?style=flat-square&color=f59e0b" alt="GitHub Stars"></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/DeepforThink/KnowScribe?style=flat-square&color=3b82f6" alt="MIT License"></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776ab?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/Obsidian-Native%20Vault-7c3aed?style=flat-square&logo=obsidian&logoColor=white" alt="Obsidian Native">
  <img src="https://img.shields.io/badge/Domain%20Profiles-5%20Built--in-10b981?style=flat-square" alt="5 Domain Profiles">
  <img src="https://img.shields.io/badge/Zero-Docker%20%2F%20Homebrew-64748b?style=flat-square" alt="Zero Docker">
</p>

<p align="center">
  <em>Not another "TL;DR" video summarizer.</em><br/>
  <strong>KnowScribe</strong> is a local-first, multimodal, anti-AI-slop <strong>Course-to-Textbook</strong> engine inspired by classic university lecture scribes (like Berkeley CS 285 <code>RL-notes</code>).
</p>

<p align="center">
  <a href="#-why-knowscribe">Why KnowScribe</a> •
  <a href="#-before-vs-after-real-cs-285-comparison">Before vs. After</a> •
  <a href="#-architecture">Architecture</a> •
  <a href="#-domain-profiles">Domain Profiles</a> •
  <a href="#-live-showcase-included">Live Showcase</a> •
  <a href="#-quick-start">Quick Start</a> •
  <a href="#-roadmap">Roadmap</a>
</p>

</div>

---

## 💡 Why KnowScribe?

Most AI video summarizers optimize for **speed** (*"give me a 3-bullet TL;DR so I can skip watching"*).

That works for casual browsing—but **fails catastrophically for genuine learning**. When you are actually trying to master **Deep RL / Embodied AI math**, **systems codebases**, **biomechanics & fitness coaching**, **financial causal analysis**, or **music theory**, generic AI summaries destroy the exact derivations, caveats, visual demonstrations, and spontaneous spoken insights a first-time learner needs to understand *why* something works.

**KnowScribe** fixes this at the pipeline level—not just with a prompt:

| Dimension | Generic AI Video Summarizers | **KnowScribe** |
| :--- | :--- | :--- |
| **Core Goal** | Quick TL;DR ("skip the video") | **Deep Mastery ("build a personal textbook")** |
| **Source Materials** | Single video URL only | **Official course site crawler**: auto-fuses PDF slides, discussion proofs, homeworks & playlists |
| **Version Alignment** | Blindly summarizes whatever link is pasted | **Built-in `verify-alignment`**: catches semester/edition mismatches (e.g., *Spring 2026 slides vs. Fall 2023 video*) |
| **Spoken Teacher Gold** | Uniformly compresses transcript into generic bullets | **3-Tier resilient audio/transcript fetcher** + **Concept-Anchored Insight Miner** capturing live analogies & Q&A |
| **Visual Understanding** | Text-only subtitles or decorative random screenshots | Renders vector/image slide formulas (`pypdfium2`) + extracts sharpest semantic video keyframes (`imageio-ffmpeg`) |
| **Writing Style** | Robotic AI templates (*"In this video..."*, repetitive Callout spam) | **Human-Flow 2-Stage Synthesis**: natural cadence, zero skipped algebra, sparse high-value diagrams |
| **Series Continuity** | Every episode is an isolated island | **Cross-lecture `course_memory.json`**: unified notation table, wiki-links & global Mermaid knowledge graph |
| **Output Format** | Locked inside a SaaS web viewer | **100% Local-First Obsidian Vault** (pure Markdown + offline assets) |

---

## 🔍 Before vs. After: Real CS 285 Comparison

Tested directly on **UC Berkeley CS 185/285 (Spring 2026) — Lecture 3 (*Flow Matching, Action Chunking & $\pi_0$*)**:

<table>
<thead>
<tr>
<th width="42%">❌ Generic AI Video Summarizer</th>
<th width="58%">✅ KnowScribe Output (<a href="KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/03_Behavioral_Cloning_Part2.md">Read Full Note</a>)</th>
</tr>
</thead>
<tbody>
<tr>
<td valign="top">
<ul>
<li><em>"In this video, the professor introduces imitation learning, discusses causal confusion, and explains how Flow Matching and Action Chunking improve performance."</em></li>
<li>Skips every equation on <code>lec-3.pdf</code> because formulas are embedded as vector graphics.</li>
<li>Silently pairs outdated Fall 2023 videos with Spring 2026 slides.</li>
<li>Repeats the same rigid <em>Motivation → Summary → Takeaways</em> template in every section.</li>
<li>Misses every live classroom Q&A.</li>
</ul>
</td>
<td valign="top">
<ul>
<li><strong>Auto-verifies</strong> <code>spring_2026 == spring_2026</code> alignment and catches that Lecture 3 video ends at Slide 15 while Slides 16–32 spill into the first 25 mins of Lecture 4.</li>
<li><strong>Preserves real classroom insights</strong>: why closing your eyes eliminates distributional shift, real self-driving "hood-tilting detectors", and why autoregressive discretization <em>must pass the sampled action, not probabilities</em>.</li>
<li><strong>Explains the core math intuition</strong>: how random noise-action pairing in Flow Matching averages contradictory straight lines into a smooth curved bifurcating vector field (plus catches a sign typo on Slide 15!).</li>
<li><strong>Embeds visuals only where diagrams beat text</strong> (e.g., $\pi_0$ VLM + Action Expert architecture & Action Chunking).</li>
</ul>
</td>
</tr>
</tbody>
</table>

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
        F --> H["insight_miner.py<br/>(Teacher Analogies & Q&A)"]
        H --> I["note_writer.py<br/>(2-Stage Anti-Template Writer)"]
        G --> I
        P["profiles/*.yaml<br/>(Domain Expert Rules)"] --> I
        M["course_memory.json<br/>(Notation & Concept Graph)"] <--> I
    end

    subgraph Export["4. Local-First Export"]
        I --> V["Obsidian Vault<br/>(Markdown + Local Assets + Mermaid)"]
    end
```

### Repository Structure

```text
KnowScribe/
├── knowscribe/
│   ├── cli.py                        # Unified CLI (7 subcommands)
│   ├── ingestors/
│   │   ├── course_crawler.py         # Official course webpage -> slides, sections, HWs, playlists
│   │   ├── media_fetcher.py          # 3-Tier resilient transcript & audio-only ASR fallback
│   │   └── alignment.py              # Slide-to-Video term & topic overlap alignment checker
│   ├── perception/
│   │   ├── slide_processor.py        # PDF text + high-DPI PNG rendering (pypdfium2, no Poppler)
│   │   └── keyframe_extractor.py     # Sharpness-filtered semantic video frames (bundled imageio-ffmpeg)
│   ├── synthesis/
│   │   ├── insight_miner.py          # Concept-anchored spoken pedagogical insight extractor
│   │   ├── note_writer.py            # Two-stage human-flow, anti-template note synthesizer
│   │   └── course_memory.py          # Cross-lecture notation table & prerequisite memory
│   └── exporters/
│       └── obsidian.py               # Ready-to-open Obsidian Vault initializer
├── profiles/                         # Community-extensible YAML Domain Profiles
├── KnowledgeVault/                   # Live Showcase: UC Berkeley CS 285 (Spring 2026) Complete 25/25 Lectures
└── tests/                            # Automated unit tests
```

---

## 🧩 Domain Profiles

Different disciplines have completely different **essences** and **visual anchors**. KnowScribe uses pluggable YAML profiles in [`profiles/`](profiles/) so one engine adapts cleanly across fields—no code changes required:

| Profile | Target Domain | Visual Focus | What It Refuses to Skip |
| :--- | :--- | :--- | :--- |
| [`academic_math.yaml`](profiles/academic_math.yaml) | AI / Embodied RL / Math | Diagrams, proofs, architectures | Zero-skip derivations, notation consistency, subtle assumptions |
| [`code_engineering.yaml`](profiles/code_engineering.yaml) | Codebases & Systems | Architecture, tensor shapes, debug logs | Abstraction boundaries, CLI flags, edge cases, exact shapes |
| [`fitness_biomechanics.yaml`](profiles/fitness_biomechanics.yaml) | Strength & Hypertrophy Coaching | Anatomy, joint angles, **Wrong vs. Right frames** | Moment arms, coaching cues, compensation mechanics, injury risks |
| [`finance_investing.yaml`](profiles/finance_investing.yaml) | Markets, Macro & Valuation | K-line structures, financial tables, curves | Causal transmission chains, `[Fact]` vs `[Opinion]`, invalidation bounds |
| [`music_theory.yaml`](profiles/music_theory.yaml) | Harmony & Ear Training | Staff notation, keyboard/fretboard, circle of 5ths | Dual Roman numeral + pitch spellings, voice-leading, ear tension/resolution |

> Want to add **Medicine**, **Law**, **Photography**, or **Language Learning**? Drop a YAML file into `profiles/` and open a PR — see [CONTRIBUTING.md](CONTRIBUTING.md)!

---

## 📚 Live Showcase Included (Full 25/25 Lectures)

Clone this repo and open [`KnowledgeVault/`](KnowledgeVault/) directly in **Obsidian** (*Open folder as vault*) to explore the **entire 25-lecture progression** of **UC Berkeley CS 185/285: Deep Reinforcement Learning (Spring 2026)** — grounded in all 25 official Spring 2026 slide decks, all 9 discussion section proof handouts, all 5 homeworks, and verified Spring 2026 spoken lecture insights:

- 🗺️ [**Full-Course Overview & Mermaid Knowledge Graph**](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/00_CS285_Course_Overview.md) — Complete 25-lecture index, official resources & unified notation table
- 📖 **Lectures 01–04 (Foundations & Modern BC)**: [[01](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/01_Introduction.md)] Intro · [[02](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/02_Behavioral_Cloning_Part1.md)] $O(\epsilon H^2)$ Shift & DAgger · [[03](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/03_Behavioral_Cloning_Part2.md)] Flow Matching, Action Chunking & $\pi_0$ · [[04](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/04_RL_Basics.md)] MDPs & Taxonomy
- 📖 **Lectures 05–10 (PG, Actor-Critic & Value-Based RL)**: [[05](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/05_Policy_Gradients.md)] REINFORCE · [[06](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/06_Actor_Critic.md)] Actor-Critic & GAE · [[07](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/07_Value_Based_RL.md)] Bellman Contraction · [[08](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/08_Q_Learning_in_Practice.md)] DQN / TD3 / SAC · [[09](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/09_Off_Policy_Policy_Gradients.md)] Perf Diff Lemma · [[10](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/10_Advanced_Policy_Gradients_TRPO_PPO.md)] TRPO & PPO
- 📖 **Lectures 11–14 (Probabilistic RL & LLM RL)**: [[11](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/11_Variational_Inference.md)] ELBO & VAEs · [[12](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/12_Variational_Inference_in_RL.md)] VI in RL · [[13](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/13_Control_as_Inference.md)] Control as Inference, SAC & MaxEnt IRL · [[14](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/14_LLM_RL.md)] LLM RL (GRPO, DPO & Schulman $k_3$)
- 📖 **Lectures 15–18 (Model-Based & Offline RL)**: [[15](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/15_Model_Based_RL_Part1.md)] Ensembles & Model Exploitation · [[16](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/16_Model_Based_RL_Part2.md)] MPC, LQR, MBPO & Dreamer · [[17](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/17_Offline_RL_Part1.md)] OOD Shift & Stitching · [[18](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/18_Offline_RL_Part2.md)] AWAC, IQL, CQL & Flow Q-Learning
- 📖 **Lectures 19–25 (Exploration, Theory, Multi-Task & Open Problems)**: [[19](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/19_Exploration.md)] UCB / RND · [[20](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/20_RL_Theory.md)] Simulation Lemma · [[21](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/21_Midterm_Review_Part1.md)] / [[22](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/22_Midterm_Review_Part2.md)] Midterm Syntheses · [[23](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/23_Advanced_Exploration_and_Skills.md)] DIAYN & Go-Explore · [[24](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/24_Multi_Task_and_Hierarchical_RL.md)] HER / SR / Meta-RL · [[25](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/25_Challenges_and_Open_Problems.md)] Open Problems

<details>
<summary>🖼️ Preview: Sparse High-Value Visual Diagrams Embedded in the Showcase</summary>
<br/>
<table>
<tr>
<td align="center" width="50%">
<img src="KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/assets/lec03/slide_18.png" alt="pi0 Architecture" /><br/>
<sub>Lecture 3: π₀ VLM + Flow Matching Action Expert</sub>
</td>
<td align="center" width="50%">
<img src="KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/assets/lec04/slide_36.png" alt="RL Sample Efficiency Spectrum" /><br/>
<sub>Lecture 4: Off-Policy vs. On-Policy Sample Efficiency Spectrum</sub>
</td>
</tr>
</table>
</details>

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

### 2. Configure Your Model (Free or Low-Cost OpenAI-Compatible APIs)

```bash
cp .env.example .env
```

Edit `.env` to plug in any OpenAI-compatible provider:

| Provider | Cost | `LLM_BASE_URL` Example |
| :--- | :--- | :--- |
| **Google Gemini** (OpenAI-compat) | Free tier available | `https://generativelanguage.googleapis.com/v1beta/openai/` |
| **DeepSeek** | Ultra-low cost | `https://api.deepseek.com/v1` |
| **Qwen (DashScope)** | Free tier / low cost | `https://dashscope.aliyuncs.com/compatible-mode/v1` |
| **Local Ollama** | 100% Free & Offline | `http://localhost:11434/v1` |
| **SiliconFlow ASR** (`SenseVoiceSmall`) | Free Tier-3 audio fallback | `https://api.siliconflow.cn/v1` |

### 3. Run the End-to-End Workflow

```bash
# Step 1: Discover official course slides, handouts & playlists
knowscribe crawl \
  --url "https://rail.eecs.berkeley.edu/deeprlcourse-sp26/" \
  --out data/manifest.json

# Step 2: Extract PDF slide text & high-DPI PNGs
knowscribe extract-slides \
  --pdf data/lec-4.pdf \
  --out-json data/lec4_slides.json \
  --render-dir KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/assets/lec04

# Step 3: Fetch full spoken transcript (3-tier resilient fallback)
knowscribe fetch-transcript \
  --url "https://www.youtube.com/watch?v=FcpIul7rAEE" \
  --work-dir data/lec4_audio \
  --out-json data/lec4_transcript.json

# Step 4: Verify slides and video belong to the exact same term & lecture!
knowscribe verify-alignment \
  --slides-json data/lec4_slides.json \
  --transcript-json data/lec4_transcript.json \
  --slides-hint "deeprlcourse-sp26/lec-4.pdf"

# Step 5: Generate human-flow study notes directly into Obsidian
knowscribe synthesize \
  --profile profiles/academic_math.yaml \
  --slides-json data/lec4_slides.json \
  --transcript-json data/lec4_transcript.json \
  --out KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/04_RL_Basics.md \
  --memory KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/course_memory.json \
  --assets-prefix assets/lec04
```

<details>
<summary>📋 Full CLI Command Reference</summary>

| Command | Purpose |
| :--- | :--- |
| `knowscribe init-vault --vault <dir>` | Create a pre-configured Obsidian Vault with English domain folders |
| `knowscribe crawl --url <url> --out <json>` | Scrape official course website for slides, sections, homeworks & videos |
| `knowscribe extract-slides --pdf <pdf> --out-json <json> --render-dir <dir>` | Extract PDF text + render crisp PNGs (`pypdfium2`) |
| `knowscribe fetch-transcript --url <url> --work-dir <dir> --out-json <json>` | 3-Tier transcript & audio-ASR fetcher (supports `--cookies-from-browser`) |
| `knowscribe verify-alignment --slides-json <json> --transcript-json <json>` | Check semester/edition consistency & keyword overlap before synthesis |
| `knowscribe keyframe --video <mp4> --timestamp <sec> --out <png>` | Extract sharpest non-blurred frame around a semantic demonstration moment |
| `knowscribe synthesize --profile <yaml> ...` | Run two-stage human-flow writer + update `course_memory.json` |

</details>

### 4. Run Tests

```bash
python -m unittest discover -s tests -v
```

---

## 🗺 Roadmap

- [x] **v0.1.0** — Core modular pipeline (`crawl`, `extract-slides`, 3-tier `fetch-transcript`, `verify-alignment`, `keyframe`, 2-stage human-flow `synthesize`, `course_memory`) + 5 Domain Profiles + CS 285 Spring 2026 Showcase (Lectures 1–5)
- [ ] **v0.2.0** — Automated multimodal VLM slide/keyframe reader (feed rendered formulas & fitness form frames directly into Vision LLMs before Stage 2 writing)
- [ ] **v0.3.0** — Playlist / Bilibili multi-P batch runner & auto-generated cross-lecture Course Overview aggregator
- [ ] **v0.4.0** — Lightweight local Web UI (pick profile, drop course URL/video, monitor progress) + Agent Skill / MCP Server integration
- [ ] **Community Showcases** — Non-slide real-video showcases for Fitness Biomechanics (Wrong vs. Right frames), Finance K-line causal breakdowns, and Music Theory sheet-music notes

---

## 🤝 Contributing & Acknowledgements

- Inspired by the clarity and pedagogical rigor of [Hidden-Hyperparameter/RL-notes](https://github.com/Hidden-Hyperparameter/RL-notes) and UC Berkeley CS 185/285 taught by Prof. Sergey Levine.
- Contributions—especially new **Domain Profiles (`profiles/*.yaml`)**, ingestors, and multi-domain showcases—are warmly welcome! See [CONTRIBUTING.md](CONTRIBUTING.md).

## 📄 License

Released under the [MIT License](LICENSE). If KnowScribe helps you genuinely master a tough course, consider giving it a ⭐!
