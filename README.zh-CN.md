<div align="center">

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

## 仓库内置案例

克隆后可直接用 Obsidian 打开 [`KnowledgeVault/`](KnowledgeVault/)，或运行 `knowscribe serve` 在浏览器中浏览与一键导出。

| 系列 | 数据形态 | 收录规模 | 入口 |
| :--- | :--- | :--- | :--- |
| **UC Berkeley CS 185/285 (Spring 2026)** | 官方 PDF 讲义 + 字幕（零视频下载） | 全 25 讲 · 63 张图解 | [总览](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/00_CS285_Course_Overview.md) · [关系图](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/00_Knowledge_Graph.md) · [白板](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/00_Knowledge_Graph.canvas) |
| **好人松松（B站全频道）** | 16:9 无外挂字幕长视频（全量音频 + 抽帧） | 全部 12 集（约 12h）· 88 张图 · 134 处跳转 | [总览](KnowledgeVault/Fitness/Haoren-Songsong-Fitness/00_Haoren_Songsong_Course_Overview.md) · [关系图](KnowledgeVault/Fitness/Haoren-Songsong-Fitness/00_Knowledge_Graph.md) · [白板](KnowledgeVault/Fitness/Haoren-Songsong-Fitness/00_Knowledge_Graph.canvas) |
| **谭成义（核心训练教学）** | 9:16 健身房实拍（剔除 Vlog，按部位合并去重） | 56 期 → 7 篇手册（约 15h）· 84 张图 · 174 处跳转 | [总览](KnowledgeVault/Fitness/Tan-Chengyi-Biomechanics/00_Tan_Chengyi_Training_Overview.md) · [关系图](KnowledgeVault/Fitness/Tan-Chengyi-Biomechanics/00_Knowledge_Graph.md) · [白板](KnowledgeVault/Fitness/Tan-Chengyi-Biomechanics/00_Knowledge_Graph.canvas) |

### 实测生成效果（取自 `KnowledgeVault/`）

**官网讲义型课程（CS 285）：**

<table>
<tr>
<td align="center" width="50%">
<img src="KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/assets/lec03/slide_18.png" alt="pi0 架构" /><br/>
<sub><a href="KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/03_Behavioral_Cloning_Part2.md">Lecture 3</a> — π₀ VLM + Flow Matching Action Expert</sub>
</td>
<td align="center" width="50%">
<img src="KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/assets/lec04/slide_36.png" alt="RL 样本效率" /><br/>
<sub><a href="KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/04_RL_Basics.md">Lecture 4</a> — 样本效率光谱</sub>
</td>
</tr>
</table>

**16:9 无外挂字幕长课（好人松松）：**

<table>
<tr>
<td align="center" width="33%">
<img src="KnowledgeVault/Fitness/Haoren-Songsong-Fitness/assets/ep10/cable_vs_db_moment_arm.png" alt="力臂对比" /><br/>
<sub><a href="KnowledgeVault/Fitness/Haoren-Songsong-Fitness/10_Anatomy_Ep3_Shoulder_Training.md">Ep 10</a> · <a href="https://www.bilibili.com/video/BV167LAzaE14/?t=2032">33:52</a> 龙门架 vs. 哑铃力臂</sub>
</td>
<td align="center" width="33%">
<img src="KnowledgeVault/Fitness/Haoren-Songsong-Fitness/assets/ep12/elbow_angle_torque_curve.png" alt="力矩曲线" /><br/>
<sub><a href="KnowledgeVault/Fitness/Haoren-Songsong-Fitness/12_Anatomy_Ep5_Arms_and_Abs.md">Ep 12</a> · <a href="https://www.bilibili.com/video/BV1X1Lj66ENe/?t=2560">42:40</a> 关节角度–肌群力矩</sub>
</td>
<td align="center" width="33%">
<img src="KnowledgeVault/Fitness/Haoren-Songsong-Fitness/assets/ep05/02_macro_quota_table.png" alt="碳蛋脂配额表" /><br/>
<sub><a href="KnowledgeVault/Fitness/Haoren-Songsong-Fitness/05_Beginner_Nutrition_Complete_Handbook.md">Ep 05</a> · <a href="https://www.bilibili.com/video/BV1yX4y1q7LP/?t=6564">1:49:24</a> 增减脂碳蛋脂配额</sub>
</td>
</tr>
</table>

**9:16 健身房实拍动作对比（谭成义）：**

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
<img src="KnowledgeVault/Fitness/Tan-Chengyi-Biomechanics/assets/ch02_chest/pecdeck_wrong_elbow_bend.png" width="200" alt="错误蝴蝶机" /><br/>
<sub>❌ <a href="https://www.bilibili.com/video/BV1PcNQ6AE3f/?t=415">06:55</a> 夹胸屈肘角度塌陷</sub>
</td>
<td align="center" width="25%">
<img src="KnowledgeVault/Fitness/Tan-Chengyi-Biomechanics/assets/ch02_chest/pecdeck_right_form.png" width="200" alt="正确蝴蝶机" /><br/>
<sub>✅ <a href="https://www.bilibili.com/video/BV1PcNQ6AE3f/?t=335">05:35</a> 锁肘角、肘窝朝前</sub>
</td>
</tr>
</table>

<details>
<summary>展开查看仓库内全部 44 篇笔记</summary>

- **CS 285（25/25）**：[总览](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/00_CS285_Course_Overview.md) · [01](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/01_Introduction.md) [02](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/02_Behavioral_Cloning_Part1.md) [03](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/03_Behavioral_Cloning_Part2.md) [04](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/04_RL_Basics.md) [05](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/05_Policy_Gradients.md) [06](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/06_Actor_Critic.md) [07](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/07_Value_Based_RL.md) [08](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/08_Q_Learning_in_Practice.md) [09](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/09_Off_Policy_Policy_Gradients.md) [10](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/10_Advanced_Policy_Gradients_TRPO_PPO.md) [11](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/11_Variational_Inference.md) [12](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/12_Variational_Inference_in_RL.md) [13](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/13_Control_as_Inference.md) [14](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/14_LLM_RL.md) [15](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/15_Model_Based_RL_Part1.md) [16](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/16_Model_Based_RL_Part2.md) [17](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/17_Offline_RL_Part1.md) [18](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/18_Offline_RL_Part2.md) [19](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/19_Exploration.md) [20](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/20_RL_Theory.md) [21](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/21_Midterm_Review_Part1.md) [22](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/22_Midterm_Review_Part2.md) [23](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/23_Advanced_Exploration_and_Skills.md) [24](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/24_Multi_Task_and_Hierarchical_RL.md) [25](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/25_Challenges_and_Open_Problems.md)
- **好人松松（12/12）**：[总览](KnowledgeVault/Fitness/Haoren-Songsong-Fitness/00_Haoren_Songsong_Course_Overview.md) · [01](KnowledgeVault/Fitness/Haoren-Songsong-Fitness/01_Training_Overview_Split_Selection_Loading.md) [02](KnowledgeVault/Fitness/Haoren-Songsong-Fitness/02_Beginner_Training_Complete_Handbook.md) [03](KnowledgeVault/Fitness/Haoren-Songsong-Fitness/03_Lifestyle_Diet_and_Training_Toolkit.md) [04](KnowledgeVault/Fitness/Haoren-Songsong-Fitness/04_Beginner_Fat_Loss_Complete_Handbook.md) [05](KnowledgeVault/Fitness/Haoren-Songsong-Fitness/05_Beginner_Nutrition_Complete_Handbook.md) [06](KnowledgeVault/Fitness/Haoren-Songsong-Fitness/06_Lifestyle_Fat_Loss_Canteen_and_Takeout.md) [07](KnowledgeVault/Fitness/Haoren-Songsong-Fitness/07_Fat_Loss_Plateau_9_Root_Causes.md) [08](KnowledgeVault/Fitness/Haoren-Songsong-Fitness/08_Anatomy_Ep1_Joint_Mechanics.md) [09](KnowledgeVault/Fitness/Haoren-Songsong-Fitness/09_Anatomy_Ep2_Chest_Training.md) [10](KnowledgeVault/Fitness/Haoren-Songsong-Fitness/10_Anatomy_Ep3_Shoulder_Training.md) [11](KnowledgeVault/Fitness/Haoren-Songsong-Fitness/11_Anatomy_Ep4_Back_Training.md) [12](KnowledgeVault/Fitness/Haoren-Songsong-Fitness/12_Anatomy_Ep5_Arms_and_Abs.md)
- **谭成义（56 期 → 7 篇）**：[总览](KnowledgeVault/Fitness/Tan-Chengyi-Biomechanics/00_Tan_Chengyi_Training_Overview.md) · [01 背](KnowledgeVault/Fitness/Tan-Chengyi-Biomechanics/01_Back_Training_Mastery.md) · [02 胸](KnowledgeVault/Fitness/Tan-Chengyi-Biomechanics/02_Chest_Training_Mastery.md) · [03 肩](KnowledgeVault/Fitness/Tan-Chengyi-Biomechanics/03_Shoulder_Training_Mastery.md) · [04 腿臀](KnowledgeVault/Fitness/Tan-Chengyi-Biomechanics/04_Legs_and_Glutes_Mastery.md) · [05 臂腹](KnowledgeVault/Fitness/Tan-Chengyi-Biomechanics/05_Arms_and_Abs_Mastery.md) · [06 康复](KnowledgeVault/Fitness/Tan-Chengyi-Biomechanics/06_Joint_Rehab_Posture_and_Recovery.md) · [07 分化](KnowledgeVault/Fitness/Tan-Chengyi-Biomechanics/07_Training_Splits_and_Programming_Logic.md)

</details>

---

## 快速开始与部署

纯 Python 3.10+ 环境（`pypdfium2` 和 `imageio-ffmpeg` 自带二进制，无需安装 Homebrew、Poppler 或 Node）。

### 本地安装并启动 Web 控制台

```bash
git clone https://github.com/DeepforThink/KnowScribe.git
cd KnowScribe
bash scripts/install.sh

# 启动本地 Web 界面（http://127.0.0.1:8765）：浏览笔记、查看模板、打包导出 ZIP
source .venv/bin/activate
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

### 独立命令行一键全流程（`knowscribe run`，无需 AI Agent）

安装可选离线语音转写扩展（`sherpa-onnx` + 量化 `SenseVoiceSmall`，本地 CPU 直接跑，不依赖云端 Whisper 接口），一条命令完成无字幕视频总结：

```bash
pip install -e ".[asr]"
cp .env.example .env   # 配置 LLM_API_KEY、LLM_BASE_URL、LLM_MODEL（及可选 VLM_MODEL）

knowscribe run "https://www.bilibili.com/video/BV1ww4m1q7vU/" \
  --profile profiles/fitness_biomechanics.yaml \
  --out KnowledgeVault/Fitness/07_Plateau.md \
  --export all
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
├── synthesis/     # insight_miner、note_writer（两阶段写作 + 4 模式）、course_memory
├── quality/       # auditor（`knowscribe audit`：中文标题/孤立图/跳转链接/套话质检）
├── exporters/     # obsidian、notion、logseq、siyuan、anki、mindmap、graph（Mermaid/Canvas/HTML）、converters、registry
├── pipeline.py    # 独立断点续传编排器（`knowscribe run`）
├── web.py         # 标准库 Web 控制台（`knowscribe serve`，笔记/图谱/导出）
└── cli.py         # 13 个 CLI 子命令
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
knowscribe run "https://www.bilibili.com/video/BV1ww4m1q7vU/" --profile profiles/fitness_biomechanics.yaml --out KnowledgeVault/07_Plateau.md --export all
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
