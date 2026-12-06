# KnowScribe

> **Not another TL;DR video summarizer.**
> **KnowScribe** is a local-first, multimodal, anti-AI-slop **Course-to-Textbook engine** for Obsidian — turning lecture series, official slides/handouts, and coaching videos into human-flow, deep study notes.

## Why KnowScribe?

Most AI video summarizers optimize for **speed ("TL;DR so I don't have to watch")**. For real learning — whether it's Deep RL math derivations, embodied AI architectures, biomechanics coaching, financial causal chains, or music theory — generic summaries destroy the exact derivations, caveats, and spoken intuitions a beginner needs to truly understand the subject.

**KnowScribe** is built around five core principles:

1. **Resource-First Discovery (`knowscribe crawl`)**
   Before touching a video, crawl the official course webpage to discover official PDF slides, discussion section proofs, homeworks, and playlists.
2. **Guaranteed 100% Spoken Lecture Coverage (`knowscribe fetch-transcript`)**
   Great teachers shine in their spontaneous spoken explanations. KnowScribe uses a resilient **3-tier audio/transcript pipeline** to never drop parts under rate limits:
   - *Tier 1*: `youtube-transcript-api` (fast, polite timedtext API — avoids `yt-dlp` HTTP 429s)
   - *Tier 2*: Throttled `yt-dlp` subtitle extraction with optional browser cookies
   - *Tier 3*: Audio-only stream download + OpenAI-compatible ASR fallback (e.g., SiliconFlow free `FunAudioLLM/SenseVoiceSmall` or Whisper)
3. **True Multimodal Grounding (`knowscribe extract-slides` & `knowscribe keyframe`)**
   - Renders official PDF slides via `pypdfium2` (catching vector/image equations invisible to text parsers).
   - Extracts sharpest non-blurred video keyframes around semantic timestamps via bundled `imageio-ffmpeg` (no Homebrew or Docker needed) — ideal for fitness right-vs-wrong form comparisons, sheet music, live coding, and K-line charts.
4. **Human-Flow, Anti-Template Synthesis (`knowscribe synthesize`)**
   - Mines high-signal teacher spoken insights around core concepts (`insight_miner.py`).
   - Runs a two-stage section-by-section writer modeled after top human lecture notes (e.g., [Hidden-Hyperparameter/RL-notes](https://github.com/Hidden-Hyperparameter/RL-notes)): natural paragraph cadence, crisp inline remarks, zero skipped derivations, and sparse high-value diagrams.
   - Maintains cross-lecture `course_memory.json` (unified notation table + Obsidian wiki-links).
5. **Extensible YAML Domain Profiles (`profiles/*.yaml`)**
   Built-in expert profiles for **Academic Math / Embodied AI**, **Code Engineering**, **Fitness Biomechanics**, **Finance & Investing**, and **Music Theory** — contributions via PR welcome!

## Architecture

```text
KnowScribe/
├── knowscribe/
│   ├── cli.py                        # Unified CLI: init-vault | crawl | extract-slides | fetch-transcript | verify-alignment | keyframe | synthesize
│   ├── ingestors/
│   │   ├── course_crawler.py         # Official course webpage -> slides, sections, HWs, playlists
│   │   ├── media_fetcher.py          # 3-Tier resilient transcript & audio-only ASR fallback
│   │   └── alignment.py              # Slide-to-Video term & keyword overlap alignment checker
│   ├── perception/
│   │   ├── slide_processor.py        # PDF text + high-DPI PNG rendering (pypdfium2)
│   │   └── keyframe_extractor.py     # Sharpness-filtered semantic video frame extraction (imageio-ffmpeg)
│   ├── synthesis/
│   │   ├── insight_miner.py          # Concept-anchored teacher spoken-insight extractor
│   │   ├── note_writer.py            # Human-flow two-stage anti-AI-slop writer
│   │   └── course_memory.py          # Cross-lecture notation table & concept graph
│   └── exporters/
│       └── obsidian.py               # Ready-to-open Obsidian Vault generator
├── profiles/                         # Community-extensible YAML domain profiles
├── KnowledgeVault/                   # Live Showcase: UC Berkeley CS 285 Lectures 1–5
└── tests/                            # Automated unit tests
```

## Live Showcase Included

Open `KnowledgeVault/` directly in **Obsidian** (*Open folder as vault*) to inspect a complete 5-lecture progression for **UC Berkeley CS 185/285: Deep Reinforcement Learning** (Lectures 1–5: Introduction, Behavioral Cloning & $O(\epsilon H^2)$ proof, Flow Matching / Action Chunking / $\pi_0$, RL Basics, and Policy Gradients), grounded in official Spring 2026 slides, discussion sections, homeworks, and spoken lecture transcripts.

## Quick Start

```bash
# 1. Install in a local virtual environment (Python 3.10+, zero Docker/Homebrew required)
python3 -m venv .venv
source .venv/bin/activate
pip install -e .

# 2. Configure your OpenAI-compatible LLM (Gemini / DeepSeek / Qwen / OpenAI / Ollama)
cp .env.example .env

# 3. Crawl an official course page
knowscribe crawl --url "https://rail.eecs.berkeley.edu/deeprlcourse-sp26/" --out data/manifest.json

# 4. Extract slides + resilient spoken transcript
knowscribe extract-slides --pdf data/lec-4.pdf --out-json data/lec4_slides.json --render-dir KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/assets/lec04
knowscribe fetch-transcript --url "https://www.youtube.com/watch?v=jds0Wh9jTvE" --work-dir data/lec4_audio --out-json data/lec4_transcript.json

# 5. Generate human-flow study notes directly into Obsidian
knowscribe synthesize \
  --profile profiles/academic_math.yaml \
  --slides-json data/lec4_slides.json \
  --transcript-json data/lec4_transcript.json \
  --out KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/04_RL_Basics.md \
  --memory KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/course_memory.json \
  --assets-prefix assets/lec04
```

## Contributing

Want to add a new domain profile (e.g. Medicine, Law, Photography, Language Learning)? See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

MIT
