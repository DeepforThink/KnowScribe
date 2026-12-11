<div align="center">

<img src="assets/logo.png" width="96" alt="KnowScribe 图标" />

# KnowScribe

**把视频课程和系列教学，整理成可长期复习的本地 Markdown 笔记。**

[English](README.md) | **简体中文**

[![License: MIT](https://img.shields.io/badge/License-MIT-3b82f6?style=flat-square)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776ab?style=flat-square)](pyproject.toml)
[![Profiles: 12](https://img.shields.io/badge/领域模板-12%20个学科-10b981?style=flat-square)](profiles/)
[![GitHub Stars](https://img.shields.io/github/stars/DeepforThink/KnowScribe?style=flat-square&color=f59e0b)](https://github.com/DeepforThink/KnowScribe/stargazers)

[设计初衷](#为什么做-knowscribe) · [内置案例](#仓库内置案例) · [快速开始](#快速开始与部署) · [多软件导出](#多软件导出) · [系统架构](#系统架构)

</div>

---

## 为什么做 KnowScribe

多数视频总结工具的目标是「**省时间**」：把一小时的视频压成五条要点，方便不看原片。这适合快速刷信息，但真要学懂一门技术、数学或动作技能时，过度压缩恰好会把最关键的部分裁掉——中间推导、前提边界、实拍动作细节，以及老师脱离 PPT 的口头补充。

**KnowScribe** 的目标反过来，优先保证「**学懂与长期复用**」：

| | 常见省流总结工具 | KnowScribe |
| :--- | :--- | :--- |
| **输入来源** | 单条视频链接 / 字幕文本 | 官网 PDF 讲义 + 播放列表；无外挂字幕时自动提取完整音轨与视频帧 |
| **版本核对** | 给什么链接就总结什么 | `verify-alignment` 自动检测学期与内容错位（如 Spring 2026 讲义配 Fall 2023 视频） |
| **视觉配图** | 纯文字或随机截图 | 矢量渲染讲义图解，或按边缘清晰度抽帧并附带可点击的 `?t=秒数` 原视频跳转链接 |
| **数据归属** | 锁在网页端 | 本地纯 Markdown + Obsidian `.canvas` 知识关系图，一键导出至 Notion、Logseq、思源、语雀/飞书、Anki 与脑图 |

---

## 仓库内置成品展示

为了保持仓库轻量、克隆即开，[`KnowledgeVault/`](KnowledgeVault/) 按 **3 种典型视频形态各精选 1 篇完整标杆成品**（共 3 篇 · 33 张精选配图），附带 [Vault 首页](KnowledgeVault/00_Vault_Home.md) 与 [知识关系图](KnowledgeVault/00_Knowledge_Graph.md)。克隆后可直接用 Obsidian 打开，或运行 `knowscribe serve` 在浏览器中查看、提交新任务与导出 ZIP。

| 视频形态 | 数据来源 | 展示成品 | 视觉与跳转 |
| :--- | :--- | :--- | :--- |
| **官网讲义型课程** | 官方 PDF 讲义 + 字幕（零视频下载） | [CS 285 Lec 03 — Flow Matching、Action Chunking 与 π₀](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/03_Behavioral_Cloning_Part2.md) | 3 张矢量渲染讲义图 |
| **16:9 无外挂字幕长课** | B 站功能解剖长课（全量离线 ASR + 抽帧） | [好人松松 Ep 10 — 肩部生物力学](KnowledgeVault/Fitness/Haoren-Songsong-Fitness/10_Anatomy_Ep3_Shoulder_Training.md) | 11 张关键帧 · 11 处 `?t=` 跳转 |
| **9:16 健身房实拍教学** | 多期同主题视频去重融合手册（剔除 Vlog） | [谭成义 Ch 01 — 背部训练完全手册](KnowledgeVault/Fitness/Tan-Chengyi-Biomechanics/01_Back_Training_Mastery.md) | 19 张实拍图 · 19 处 `?t=` 跳转 |

### 实测生成效果（取自 `KnowledgeVault/`）

**官网讲义型课程（CS 285 Lecture 3）：**

<table>
<tr>
<td align="center" width="50%">
<img src="KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/assets/lec03/slide_18.png" alt="pi0 架构" /><br/>
<sub><a href="KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/03_Behavioral_Cloning_Part2.md">Lecture 3</a> — π₀ VLM + Flow Matching Action Expert</sub>
</td>
<td align="center" width="50%">
<img src="KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/assets/lec03/slide_15.png" alt="Flow Matching ODE" /><br/>
<sub><a href="KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/03_Behavioral_Cloning_Part2.md">Lecture 3</a> — Flow Matching 向量场与 ODE 积分轨迹</sub>
</td>
</tr>
</table>

**16:9 无外挂字幕长课（好人松松 Ep 10）：**

<table>
<tr>
<td align="center" width="33%">
<img src="KnowledgeVault/Fitness/Haoren-Songsong-Fitness/assets/ep10/cable_vs_db_moment_arm.png" alt="力臂对比" /><br/>
<sub><a href="KnowledgeVault/Fitness/Haoren-Songsong-Fitness/10_Anatomy_Ep3_Shoulder_Training.md">Ep 10</a> · <a href="https://www.bilibili.com/video/BV167LAzaE14/?t=2032">33:52</a> 龙门架 vs. 哑铃力臂</sub>
</td>
<td align="center" width="33%">
<img src="KnowledgeVault/Fitness/Haoren-Songsong-Fitness/assets/ep10/mid_delt_vs_supraspinatus.png" alt="中束与冈上肌力臂" /><br/>
<sub><a href="KnowledgeVault/Fitness/Haoren-Songsong-Fitness/10_Anatomy_Ep3_Shoulder_Training.md">Ep 10</a> · <a href="https://www.bilibili.com/video/BV167LAzaE14/?t=2238">37:18</a> 肩中束 vs. 冈上肌力臂</sub>
</td>
<td align="center" width="33%">
<img src="KnowledgeVault/Fitness/Haoren-Songsong-Fitness/assets/ep10/impingement_angle_curve.png" alt="肩峰撞击角度曲线" /><br/>
<sub><a href="KnowledgeVault/Fitness/Haoren-Songsong-Fitness/10_Anatomy_Ep3_Shoulder_Training.md">Ep 10</a> · <a href="https://www.bilibili.com/video/BV167LAzaE14/?t=2848">47:28</a> 肩峰下空隙–角度曲线</sub>
</td>
</tr>
</table>

**9:16 健身房实拍动作对比（谭成义 Ch 01）：**

<table>
<tr>
<td align="center" width="25%">
<img src="KnowledgeVault/Fitness/Tan-Chengyi-Biomechanics/assets/lat_pulldown/wide_wrong_trap_compensation.png" width="200" alt="错误高位下拉" /><br/>
<sub>❌ <a href="https://www.bilibili.com/video/BV14QKF6FEkP/?t=182">03:02</a> 握宽贪深导致斜方代偿</sub>
</td>
<td align="center" width="25%">
<img src="KnowledgeVault/Fitness/Tan-Chengyi-Biomechanics/assets/lat_pulldown/wide_right_bottom_chin.png" width="200" alt="正确高位下拉" /><br/>
<sub>✅ <a href="https://www.bilibili.com/video/BV14QKF6FEkP/?t=382">06:22</a> 拉至嘴/下巴高度</sub>
</td>
<td align="center" width="25%">
<img src="KnowledgeVault/Fitness/Tan-Chengyi-Biomechanics/assets/lat_pulldown/lean_back_becomes_row.png" width="200" alt="后仰过度变划船" /><br/>
<sub>❌ <a href="https://www.bilibili.com/video/BV14QKF6FEkP/?t=612">10:12</a> 后仰过大沦为水平划船</sub>
</td>
<td align="center" width="25%">
<img src="KnowledgeVault/Fitness/Tan-Chengyi-Biomechanics/assets/lat_pulldown/trunk_right_chest_up_neutral_lumbar.png" width="200" alt="腰椎中立挺胸" /><br/>
<sub>✅ <a href="https://www.bilibili.com/video/BV14QKF6FEkP/?t=322">05:22</a> 腰椎中立、吸气撑胸</sub>
</td>
</tr>
</table>

---

## 快速开始与部署

纯 Python 3.10+ 环境（`pypdfium2` 和 `imageio-ffmpeg` 自带二进制，无需安装 Homebrew、Poppler 或 Node）。

### 本地安装并启动 Web 控制台

```bash
git clone https://github.com/DeepforThink/KnowScribe.git
cd KnowScribe
bash scripts/install.sh

# 一键体检依赖、离线 ASR 模型缓存与 .env 配置
source .venv/bin/activate
knowscribe doctor

# 启动本地 Web 控制台（http://127.0.0.1:8765）：网页贴链接跑任务并看实时进度、交互图谱与打包导出 ZIP
knowscribe serve
```

### Docker Compose 部署

```bash
docker compose up -d
# 默认映射 8765 端口，并挂载本地 ./KnowledgeVault
```

### 云端部署（Render）

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/DeepforThink/KnowScribe)

仓库包含 [`render.yaml`](render.yaml)，可直接部署 Web 控制台、课程爬虫与多软件 ZIP 导出服务。

### 独立命令行一键全流程（`knowscribe run` 与 `knowscribe run-course`，无需 AI Agent）

安装可选离线语音转写扩展（`sherpa-onnx` + 量化 `SenseVoiceSmall`，内置多镜像源自动回退，本地 CPU 直接跑），一条命令搞定单集视频、整套合集/播放列表或官网 PDF 课程：

```bash
pip install -e ".[asr]"
cp .env.example .env   # 配置 LLM_API_KEY、LLM_BASE_URL、LLM_MODEL（及可选 VLM_MODEL）
knowscribe doctor

# 1. 单条视频
knowscribe run "https://www.bilibili.com/video/BV1ww4m1q7vU/" \
  --profile profiles/fitness_biomechanics.yaml \
  --out KnowledgeVault/Fitness/07_Plateau.md \
  --export all

# 2. 整套播放列表 / B 站合集（自动断点续跑并生成总览 + 知识图谱 + Obsidian .canvas）
knowscribe run "https://www.youtube.com/playlist?list=..." \
  --profile profiles/code_engineering.yaml \
  --out KnowledgeVault/Code/MySeries --max-videos 12

# 3. 官网 PDF 课程一键全流程（抓取 PDF -> 矢量渲染 -> 字幕对齐 -> 批量成稿 + 知识图谱）
knowscribe run-course "https://rail.eecs.berkeley.edu/deeprlcourse-sp26/" \
  --profile profiles/academic_math.yaml \
  --out-dir KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL --max-lectures 10

# 4. ArXiv 论文 PDF + 讲解视频联合精读编译
knowscribe run-paper "https://arxiv.org/abs/2410.24164" \
  --video "https://www.youtube.com/watch?v=..." \
  --out KnowledgeVault/AI-Embodied-Intelligence/Pi0_Paper_Notes.md

# 5. LLM-Wiki 融合维护与主动复习（跨笔记合并去重、全库巡检、双人复盘播客）
knowscribe merge note_a.md note_b.md --out KnowledgeVault/Unified_Guide.md
knowscribe lint KnowledgeVault
knowscribe podcast KnowledgeVault/Fitness/Tan-Chengyi-Biomechanics --out-dir exports/podcast --lang zh
```

`knowscribe run` 内置断点续传状态机（`job_state.json`），自动串联：视频/音轨提取 → 平台字幕或本地离线 SenseVoiceSmall 转写 → Stage 1 大纲与关键画面时间点规划 → 视觉模型（VLM）审图与去废帧（`visual_judge.py`）→ Stage 2 写作与 `?t=秒数` 跳转链接生成 → 文末概念关系图（`## Concept Relationship Graph` Mermaid，可用 `--no-graph` 关闭）→ 自动质检与自修复（`knowscribe audit`）。

### 作为 AI 编程助手 Skill 使用

支持 Antigravity、Claude Code、Codex 与 Cursor，运行以下命令将 [`skills/knowscribe/SKILL.md`](skills/knowscribe/SKILL.md) 装入本地技能目录：

```bash
bash scripts/install-skill.sh
```

---

## 多软件导出

KnowScribe 以 Obsidian Markdown 为原始格式，按需转换成其他笔记或学习软件格式：

```bash
knowscribe export KnowledgeVault/Fitness/Tan-Chengyi-Biomechanics --to notion --out exports/notion
knowscribe export KnowledgeVault/Fitness/Haoren-Songsong-Fitness --to logseq --out exports/logseq
knowscribe export KnowledgeVault/Fitness/Haoren-Songsong-Fitness --to siyuan --out exports/siyuan
knowscribe export KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL --to anki --out exports/anki
knowscribe export KnowledgeVault/Fitness/Tan-Chengyi-Biomechanics --to mindmap --out exports/mindmap
knowscribe graph  KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL --out-dir exports/graph
knowscribe export KnowledgeVault/Fitness/Tan-Chengyi-Biomechanics --to all --out exports/all
```

支持目标：
- `notion`：生成相对路径 Markdown + 图片导入包；也支持 `knowscribe sync --to notion` 直接调用 REST API 推送（需配置 `NOTION_TOKEN`）。
- `logseq`：转换为 `pages/` 大纲缩进块、`key:: value` 属性、`[[Page]]` 链接与 `assets/`。
- `siyuan`：生成思源笔记 Markdown 目录包；也支持 `knowscribe sync --to siyuan` 经本地内核 API（`127.0.0.1:6806`）写入。
- `markdown` / `yuque` / `feishu` / `github`：通用 CommonMark/GFM，去除 Obsidian 私有语法（`github` 保留 `<img width="...">`）。
- `anki`：导出 UTF-8 `.tsv` 牌组，行内公式转为 MathJax `\(...\)`，自动提取概念卡与 ❌/✅ 正误对比卡。
- `mindmap`：导出 XMind / Markmap 可导入的 `.md` 大纲与独立交互式 `.html` 脑图。
- `graph` / `canvas`：零 LLM 成本扫描整个知识库，生成 `00_Knowledge_Graph.md`（按模块分组的 Mermaid 关系图 + 双链索引）、`00_Knowledge_Graph.canvas`（Obsidian JSON Canvas 1.0 可拖拽白板）及零外部 CDN 的交互式 `knowledge_graph.html`（亦可在 `knowscribe serve` 的 **Knowledge Graph** 标签页直接交互浏览）。

---

## 系统架构

KnowScribe 采用 **5 层解耦架构**，以本地 Obsidian Markdown 作为唯一事实源（Single Source of Truth）：上游根据视频是否有官方讲义与外挂字幕自动分流，下游通过统一转换内核一键适配到各类笔记和学习软件。

```mermaid
flowchart LR
    subgraph L1["1. 多源接入与对齐"]
        A["课程官网 / PDF 讲义"] --> C["course_crawler"]
        B["YouTube / B站 / 本地视频"] --> D["media_fetcher<br/>(字幕 / 云端 ASR)"]
        B --> D2["local_asr<br/>(sherpa-onnx 离线 SenseVoice)"]
    end

    subgraph L2["2. 双路径视觉感知"]
        C --> E["slide_processor<br/>(pypdf + pypdfium2)"]
        E --> F["alignment<br/>(学期与术语对齐)"]
        D --> F
        D2 --> G["keyframe_extractor<br/>+ visual_judge (VLM 审图)"]
        D --> G
    end

    subgraph L3["3. 领域规则驱动写作"]
        F --> H["insight_miner"]
        H --> I["note_writer / pipeline<br/>(两阶段写作 + 4 模式)"]
        G --> I
        P["profiles/*.yaml<br/>(12 套学科模板)"] --> I
        M["course_memory.json<br/>+ job_state.json"] <--> I
    end

    subgraph L4["4. 自动质检守门"]
        I --> Q["auditor<br/>(0 孤立图 / ?t= 跳转 / 自修复)"]
    end

    subgraph L5["5. 本地事实源与多端导出"]
        Q --> V["KnowledgeVault/<br/>(Obsidian Markdown)"]
        V --> X1["Notion (导入包 + API)"]
        V --> X2["Logseq / 思源 / GFM"]
        V --> X3["Anki / 脑图 / 知识图谱与白板"]
        V --> W["web.py (`knowscribe serve`)"]
    end
```

### 五层职责说明

1. **多源接入与对齐（`knowscribe/ingestors/`）**：`course_crawler` 抓取官网 PDF 讲义与播放列表；`media_fetcher` 与 `local_asr` 依次兼容平台字幕、`yt-dlp` 字幕、云端 ASR 及本地离线 `sherpa-onnx` SenseVoiceSmall；`alignment` 在写作前拦截跨学期错位。
2. **双路径视觉感知（`knowscribe/perception/`）**：有官方 PDF 的高校课程不下载视频，直接用 `pypdfium2` 矢量渲染讲义页（`slide_processor`）；无外挂字幕的实拍视频用 `imageio-ffmpeg` 在语义锚点窗口内按边缘清晰度挑帧（`keyframe_extractor`），再送入视觉模型（`visual_judge`）剔除纯口播与模糊帧并自动清理废图。
3. **领域规则驱动写作（`knowscribe/synthesis/` + `profiles/`）**：12 份 YAML 领域模板把各学科的视觉重点和写作底线与核心代码解耦。Stage 1 规划英文标题、跨集符号表（`course_memory.json`）与关键帧时间点；Stage 2 分节写作，并按横竖屏比例生成带 `?t=秒数` 跳转链接的配图表格。
4. **断点续传编排与自动质检（`knowscribe/pipeline.py`、`knowscribe/quality/`）**：`knowscribe run` 通过 `job_state.json` 记录各阶段产物支持断点续跑；成稿后由 `auditor` 自动校验零缺图、零孤立 PNG、零中文标题、100% 跳转链接与零转述套话，不通过时触发一轮定向自修复。
5. **本地事实源、知识图谱与多端导出（`knowscribe/exporters/`、`knowscribe/web.py`）**：永久笔记与精选配图存放在 `KnowledgeVault/`，临时视频与导出产物通过 `.gitignore` 隔离在 `data/` 与 `exports/`。`exporters/graph.py` 本地解析双链、模块顺序与共享概念，输出 Mermaid 图、Obsidian `.canvas` 白板与交互式力导向图；统一转换内核 `export_markdown_tree` 配合注册表分发至 Notion、Logseq、思源、语雀/飞书/GitHub、Anki 与思维导图，既可命令行调用，也可通过标准库 Web Studio 浏览器操作。

```text
knowscribe/
├── ingestors/     # course_crawler、media_fetcher、local_asr（sherpa-onnx 离线转写）、alignment
├── perception/    # slide_processor（pypdf + pypdfium2）、keyframe_extractor、visual_judge（VLM 审图）
├── synthesis/     # insight_miner、note_writer（两阶段写作 + 4 模式）、course_memory、topic_merger（`knowscribe merge`）
├── quality/       # auditor（`knowscribe audit`）、linter（`knowscribe lint`：全库断链/孤立图/合并候选巡检）
├── exporters/     # obsidian、notion、logseq、siyuan、anki、mindmap、graph（Mermaid/Canvas/HTML）、podcast、converters、registry
├── templates/     # 独立零构建 HTML 模板（`studio.html`、`graph.html`）
├── pipeline.py    # 独立断点续传单集编排器（`knowscribe run`）
├── batch.py       # 播放列表/合集批量跑与官网课程一键编排（`knowscribe run-course`）
├── paper.py       # ArXiv 论文 + 讲解视频联合精读编译器（`knowscribe run-paper`）
├── diagnostics.py # 环境体检（`knowscribe doctor`）与一行报错修复指引
├── utils.py       # 共享内置 ffmpeg、`.env` 与模板加载工具
├── web.py         # 标准库 Web 控制台（`knowscribe serve`：跑任务 + 浏览 + 图谱 + 交互翻卡自测 + 导出）
└── cli.py         # 19 个 CLI 子命令
```

### 写作模式（`--mode`）

- `textbook`（默认）：按课程逻辑完整推导，克制插图。
- `wisdom`：提炼核心论点、反常识观点、可执行方法与引用来源（适合访谈、播客）。
- `wiki-ingest`：向既有概念笔记补充双链，并追加 `wiki_log.md` 更新记录。
- `feynman`：第一性原理心智模型、误区对照表与适配 Anki 的自测题。

### 领域模板（`profiles/`）

内置 12 份 YAML 配置文件，按学科约定视觉抽取重点和写作底线：
`academic_math`、`code_engineering`、`hardware_electronics`、`fitness_biomechanics`、`medicine_clinical`、`finance_investing`、`law_jurisprudence`、`history_humanities`、`language_learning`、`music_theory`、`design_visual_arts`、`cooking_culinary`。

### 单集成本参考（`knowscribe run`）

基于真实 16 分钟无字幕视频（`BV1ww4m1q7vU`，6 张 VLM 审图、5 节写作）实测：**约 25k input + 7.7k output tokens**（本地离线 `sherpa-onnx` 语音转写与 `auditor` 质检均为 ¥0）。一集 60 分钟长课约消耗 **45k–55k input + 10k–14k output tokens**。

| 模型配置方案 | 16 分钟单集 | 60 分钟长课 | 整门课（12–25 集） |
| :--- | :---: | :---: | :---: |
| **性价比组合**（DeepSeek 写稿 + Qwen-VL / 硅基流动审图 + 本地 ASR） | ¥0.05 – ¥0.12 | ¥0.15 – ¥0.25 | 约 ¥3 – ¥6 |
| **单 Key 均衡**（Gemini 2.5 Flash 通吃 LLM + VLM） | 约 ¥0.20（免费额度内 ¥0） | 约 ¥0.33 | 约 ¥4 – ¥8 |
| **旗舰模型**（GPT / Claude Sonnet 档位） | ¥1.1 – ¥1.5 | ¥2.0 – ¥2.8 | 约 ¥30 – ¥65 |

> 提示：`.env` 支持把 `LLM_MODEL`（写稿）和 `VLM_MODEL`（审图）分开配置，审图用轻量视觉模型即可进一步降低开销。

<details>
<summary>CLI 命令速查</summary>

```bash
# 在 .env 配置 LLM_API_KEY / LLM_BASE_URL / LLM_MODEL（支持 Gemini、DeepSeek、Qwen、OpenAI、Ollama）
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

## 测试与协议

```bash
python -m unittest discover -s tests -v
```

欢迎提交新的领域模板（`profiles/*.yaml`）或导出适配器（`knowscribe/exporters/`），详见 [CONTRIBUTING.md](CONTRIBUTING.md)。本项目基于 [MIT License](LICENSE) 开源。
