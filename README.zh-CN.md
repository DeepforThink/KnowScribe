<div align="center">

# KnowScribe

### 把系列知识视频与官方讲义，沉淀为教材级的 Obsidian 深度知识库

<p align="center">
  <a href="README.md">English</a> | <strong>简体中文</strong>
</p>

<p align="center">
  <a href="https://github.com/DeepforThink/KnowScribe/stargazers"><img src="https://img.shields.io/github/stars/DeepforThink/KnowScribe?style=flat-square&color=f59e0b" alt="GitHub Stars"></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/DeepforThink/KnowScribe?style=flat-square&color=3b82f6" alt="MIT License"></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776ab?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/Obsidian-Native%20Vault-7c3aed?style=flat-square&logo=obsidian&logoColor=white" alt="Obsidian Native">
  <img src="https://img.shields.io/badge/Domain%20Profiles-5%20Built--in-10b981?style=flat-square" alt="5 套内置领域模板">
  <img src="https://img.shields.io/badge/Zero-Docker%20%2F%20Homebrew-64748b?style=flat-square" alt="零 Docker 依赖">
</p>

<p align="center">
  <em>不是又一个“省流（TL;DR）”视频总结工具。</em><br/>
  <strong>KnowScribe</strong> 是一个本地优先、多模态、反 AI 味的<strong>「视频课程 → 教材级 Obsidian 知识库」</strong>引擎，灵感源自伯克利 CS 285 <code>RL-notes</code> 等顶级大学课程讲义记录（Lecture Scribe）。
</p>

<p align="center">
  <a href="#-为什么做-knowscribe">核心理念</a> •
  <a href="#-效果对比真实-cs-285-实测">Before vs. After</a> •
  <a href="#-系统架构">系统架构</a> •
  <a href="#-可扩展领域模板">领域模板库</a> •
  <a href="#-内置真实-showcase">内置 Showcase</a> •
  <a href="#-快速开始">快速开始</a> •
  <a href="#-开发路线图">路线图</a>
</p>

</div>

---

## 💡 为什么做 KnowScribe？

市面上绝大多数 AI 视频总结工具都在优化同一件事：**“省流——帮我 30 秒看完、不用看原视频”**。

这在刷娱乐/科普视频时很爽，但在**真正啃一门硬核知识**时却是灾难：无论是**深度强化学习 / 具身智能数学推导**、**大型代码工程拆解**、**健身生物力学正误动作教学**、**金融宏观因果链复盘**还是**乐理和声训练**，普通 AI 总结总会把初学者最需要用来理解“本质”的中间推导、前提假设、反例坑点和老师的临场口头直觉一刀切掉。

**KnowScribe** 从底层工程流水线（而不只是换几句 Prompt）彻底重构了学习笔记的生成方式：

| 对比维度 | 常规“省流型” AI 视频总结工具 | **KnowScribe** |
| :--- | :--- | :--- |
| **核心目标** | 快速省流（“少看视频”） | **真正学懂（“沉淀一本可反复复习的个人教材”）** |
| **信息来源** | 只吞单条视频链接 | **官网资源优先融合**：自动抓取课程官网 Slides PDF、习题课证明、作业与播放列表 |
| **版本对应校验** | 给啥链接就瞎总结 | **内置 `verify-alignment`**：自动拦截“新 Slides 配旧视频”的学期错位（如 *Spring 2026 vs. Fall 2023*） |
| **老师口头精华** | 把几万字逐字稿平均压扁成空洞要点 | **三层容错音轨/字幕抓取** + **知识点口头精华挖掘**，重点保留老师独到类比与课堂 Q&A |
| **视觉画面理解** | 纯读字幕或事后贴几张装饰图 | `pypdfium2` 高清渲染矢量公式页 + `imageio-ffmpeg` 语义锚点最清晰抽帧（拒绝运动模糊） |
| **行文质感** | 浓重 AI 定式感（“本视频介绍了…”、满屏警告框） | **人类思维流两阶段深写**：长短句自然过渡、推导零跳步、克制精简的高价值配图 |
| **系列课连贯性** | 每集都是孤岛，前后符号打架 | **跨集 `course_memory.json`**：全课统一符号表、Obsidian 双链与全局 Mermaid 演化图 |
| **沉淀形态** | 锁死在第三方网页端，随时失效 | **100% 本地优先 Obsidian Vault**（纯 Markdown + 本地离线图片） |

---

## 🔍 效果对比：真实 CS 285 实测

以 **UC Berkeley CS 185/285（Spring 2026）— Lecture 3（Flow Matching、Action Chunking 与 $\pi_0$）** 为例：

<table>
<thead>
<tr>
<th width="42%">❌ 常规 AI 视频总结</th>
<th width="58%">✅ KnowScribe 生成效果（<a href="KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/03_Behavioral_Cloning_Part2.md">查看完整笔记</a>）</th>
</tr>
</thead>
<tbody>
<tr>
<td valign="top">
<ul>
<li><em>“本视频介绍了模仿学习中的非马尔可夫行为与因果混淆问题，并阐述了 Flow Matching 和 Action Chunking 如何有效提升策略表现……”</em></li>
<li>纯文本解析读不到 <code>lec-3.pdf</code> 里的矢量图片公式，推导全部蒸发。</li>
<li>悄悄把 Fall 2023 旧视频和 Spring 2026 新讲义混在一起，毫无察觉。</li>
<li>每一小节强行套用一模一样的<em>动机 → 定义 → 总结</em>机械模板。</li>
<li>漏掉所有珍贵的课堂现场 Q&A。</li>
</ul>
</td>
<td valign="top">
<ul>
<li><strong>自动校验对齐</strong>：确认 <code>spring_2026 == spring_2026</code>，并精准发现第 3 讲视频在 Slide 15 下课、Slides 16–32 衔接在第 4 讲前 25 分钟。</li>
<li><strong>保留老师原声神级直觉</strong>：“闭着眼睛开车反而零分布偏移”的反例、真实自动驾驶“刹车导致引擎盖前倾”的因果混淆，以及自回归离散化<strong>必须传采样值而非概率</strong>的课堂 Q&A。</li>
<li><strong>把核心数学直觉讲透</strong>：拆解 Flow Matching 随机配对为何能把互相矛盾的直线监督平均出一条光滑分叉的弯曲向量场（顺手抓出 Slide 15 更新式的正负号笔误！）。</li>
<li><strong>克制精准配图</strong>：只在图比字更直观的地方嵌入原图（如 $\pi_0$ 架构图、Action Chunking 示意图）。</li>
</ul>
</td>
</tr>
</tbody>
</table>

---

## 🏗 系统架构

```mermaid
flowchart LR
    subgraph Ingest["1. 官网优先多源接入"]
        A["课程官网 / Syllabus"] --> C["course_crawler.py"]
        B["YouTube / B站 / 本地视频"] --> D["media_fetcher.py<br/>(三层容错字幕/纯音频 ASR 兜底)"]
    end

    subgraph Percept["2. 多模态感知与一致性校验"]
        C --> E["slide_processor.py<br/>(PDF 文本 + 高清 PNG 渲染)"]
        D --> F["alignment.py<br/>(学期与核心词对齐检测)"]
        E --> F
        B --> G["keyframe_extractor.py<br/>(语义锚点清晰度优选抽帧)"]
    end

    subgraph Synth["3. 人类流两阶段深度写作"]
        F --> H["insight_miner.py<br/>(老师口头类比与 Q&A 挖掘)"]
        H --> I["note_writer.py<br/>(去 AI 定式两阶段写作)"]
        G --> I
        P["profiles/*.yaml<br/>(可插拔领域专家模板)"] --> I
        M["course_memory.json<br/>(跨集符号表与概念记忆)"] <--> I
    end

    subgraph Export["4. 本地优先知识库导出"]
        I --> V["Obsidian Vault<br/>(纯 Markdown + 离线配图 + Mermaid)"]
    end
```

### 目录结构

```text
KnowScribe/
├── knowscribe/
│   ├── cli.py                        # 统一命令行入口（7 个子命令）
│   ├── ingestors/
│   │   ├── course_crawler.py         # 课程官网爬虫 -> Slides / 习题课 / 作业 / 播放列表
│   │   ├── media_fetcher.py          # 三层容错原声抓取（含无字幕音频流 ASR 兜底）
│   │   └── alignment.py              # 材料与视频的学期/内容一致性自动校验
│   ├── perception/
│   │   ├── slide_processor.py        # PDF 文本提取 + pypdfium2 高清渲染（无需 Poppler）
│   │   └── keyframe_extractor.py     # 内置 imageio-ffmpeg 语义锚点最清晰抽帧
│   ├── synthesis/
│   │   ├── insight_miner.py          # 围绕核心知识点挖掘老师口头精华与 Q&A
│   │   ├── note_writer.py            # 反 AI 定式、自然人类流两阶段深写引擎
│   │   └── course_memory.py          # 跨集符号表与前置概念记忆维护
│   └── exporters/
│       └── obsidian.py               # 一键初始化 Obsidian Vault
├── profiles/                         # 社区可扩展 YAML 领域专家模板库
├── KnowledgeVault/                   # 内置实测 Showcase：CS 285 Spring 2026 完整 25/25 讲全套教材
└── tests/                            # 自动化单元测试
```

---

## 🧩 可扩展领域模板

不同学科的“本质”与“关键画面”截然不同。KnowScribe 通过 [`profiles/`](profiles/) 下的 YAML 配置文件驱动整套流水线，无需改动一行代码即可适配新领域：

| 模板文件 | 适用领域 | 视觉关注重点 | 严禁跳过的领域底线细节 |
| :--- | :--- | :--- | :--- |
| [`academic_math.yaml`](profiles/academic_math.yaml) | AI / 具身智能 / 数理理论 | 推导板书、架构图、实验曲线 | 无跳步推导、统一符号表、隐藏假设与记号歧义 |
| [`code_engineering.yaml`](profiles/code_engineering.yaml) | 代码工程与开源项目 | 系统架构、张量 Shape、Debug 现场 | 模块抽象边界、关键参数默认值、可复现命令与坑点 |
| [`fitness_biomechanics.yaml`](profiles/fitness_biomechanics.yaml) | 健身生物力学与动作教学 | 肌肉解剖、关节角度、**正误动作对比帧** | 阻力方向/力矩、发力 Cue、代偿机理与受伤风险 |
| [`finance_investing.yaml`](profiles/finance_investing.yaml) | 股市、宏观与估值分析 | K线量价形态、财报表格、周期曲线 | 底层因果传导链、严分 `[事实]` 与 `[观点]`、失效边界 |
| [`music_theory.yaml`](profiles/music_theory.yaml) | 乐理、和声与视唱练耳 | 五线谱、钢琴键位/指板、五度圈 | 罗马数字级数 + 具体音名双标、声部进行与听觉张力 |

> 欢迎提交 PR 贡献**医学解剖、法学案例、摄影布光、语言学习**等更多领域模板！详见 [CONTRIBUTING.md](CONTRIBUTING.md)。

---

## 📚 内置真实 Showcase（完整 25/25 讲全课）

克隆仓库后，直接在 **Obsidian** 中选择「打开本地仓库（Open folder as vault）」打开 [`KnowledgeVault/`](KnowledgeVault/)，即可直接体验 **UC Berkeley CS 185/285（Spring 2026）深度强化学习**完整 25 讲全套教材级笔记——覆盖全部 25 份 Spring 2026 官方 Slides、9 份官方习题课严格证明、5 份作业实现细节与 2026 原声洞察：

- 🗺️ [**全课总览与 Mermaid 知识演化图**](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/00_CS285_Course_Overview.md) — 完整 25 讲索引、官方资源与全课统一符号表
- 📖 **Lectures 01–04（基础与现代模仿学习）**：[[01](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/01_Introduction.md)] 导论 · [[02](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/02_Behavioral_Cloning_Part1.md)] $O(\epsilon H^2)$ 证明与 DAgger · [[03](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/03_Behavioral_Cloning_Part2.md)] Flow Matching / Action Chunking / $\pi_0$ · [[04](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/04_RL_Basics.md)] MDP 与算法全景
- 📖 **Lectures 05–10（策略梯度、Actor-Critic 与值函数方法）**：[[05](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/05_Policy_Gradients.md)] REINFORCE · [[06](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/06_Actor_Critic.md)] Actor-Critic & GAE · [[07](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/07_Value_Based_RL.md)] Bellman 压缩映射 · [[08](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/08_Q_Learning_in_Practice.md)] DQN / TD3 / SAC · [[09](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/09_Off_Policy_Policy_Gradients.md)] 性能差分引理 · [[10](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/10_Advanced_Policy_Gradients_TRPO_PPO.md)] TRPO & PPO
- 📖 **Lectures 11–14（概率推断视角与大模型 RL）**：[[11](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/11_Variational_Inference.md)] ELBO 与 VAE · [[12](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/12_Variational_Inference_in_RL.md)] VI in RL · [[13](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/13_Control_as_Inference.md)] Control as Inference / SAC / MaxEnt IRL · [[14](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/14_LLM_RL.md)] LLM RL（GRPO、DPO 与 Schulman $k_3$）
- 📖 **Lectures 15–18（Model-Based 与 Offline RL）**：[[15](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/15_Model_Based_RL_Part1.md)] 集成不确定性与模型利用 · [[16](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/16_Model_Based_RL_Part2.md)] MPC / LQR / MBPO / Dreamer · [[17](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/17_Offline_RL_Part1.md)] OOD 偏移与轨迹拼接 · [[18](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/18_Offline_RL_Part2.md)] AWAC / IQL / CQL / Flow Q-Learning
- 📖 **Lectures 19–25（探索、理论、多任务与开放前沿）**：[[19](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/19_Exploration.md)] UCB / RND · [[20](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/20_RL_Theory.md)] Simulation Lemma · [[21](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/21_Midterm_Review_Part1.md)] / [[22](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/22_Midterm_Review_Part2.md)] 期中综合复盘 · [[23](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/23_Advanced_Exploration_and_Skills.md)] DIAYN & Go-Explore · [[24](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/24_Multi_Task_and_Hierarchical_RL.md)] HER / SR / Meta-RL · [[25](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/25_Challenges_and_Open_Problems.md)] 前沿开放问题

<details>
<summary>🖼️ 预览：Showcase 中克制嵌入的高价值原课图解</summary>
<br/>
<table>
<tr>
<td align="center" width="50%">
<img src="KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/assets/lec03/slide_18.png" alt="pi0 架构图" /><br/>
<sub>Lecture 3: π₀ 预训练 VLM + Flow Matching Action Expert</sub>
</td>
<td align="center" width="50%">
<img src="KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/assets/lec04/slide_36.png" alt="RL 样本效率光谱" /><br/>
<sub>Lecture 4: Off-Policy 与 On-Policy 样本效率光谱</sub>
</td>
</tr>
</table>
</details>

---

## 🚀 快速开始

无需安装 Docker、Homebrew 或 Poppler——纯 Python 3.10+ 环境，内置 `pypdfium2` 与 `imageio-ffmpeg` 二进制。

### 1. 安装

```bash
git clone https://github.com/DeepforThink/KnowScribe.git
cd KnowScribe

python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

### 2. 配置大模型（支持各类免费 / 低成本 OpenAI 兼容接口）

```bash
cp .env.example .env
```

在 `.env` 中填入任意 OpenAI 兼容模型即可运行：

| 模型服务商 | 费用参考 | `LLM_BASE_URL` 示例 |
| :--- | :--- | :--- |
| **Google Gemini**（OpenAI 兼容） | 提供免费额度 | `https://generativelanguage.googleapis.com/v1beta/openai/` |
| **DeepSeek** | 极低成本（整门课约 1～2 元） | `https://api.deepseek.com/v1` |
| **通义千问 (DashScope)** | 含免费额度 / 低成本 | `https://dashscope.aliyuncs.com/compatible-mode/v1` |
| **本地 Ollama** | 100% 免费离线 | `http://localhost:11434/v1` |
| **硅基流动 ASR**（`SenseVoiceSmall`） | 免费 Tier-3 语音转写兜底 | `https://api.siliconflow.cn/v1` |

### 3. 运行端到端流程

```bash
# 第一步：扫描课程官网，自动发现官方 Slides、习题课与视频列表
knowscribe crawl \
  --url "https://rail.eecs.berkeley.edu/deeprlcourse-sp26/" \
  --out data/manifest.json

# 第二步：提取官方 PDF 文本并渲染高清图片
knowscribe extract-slides \
  --pdf data/lec-4.pdf \
  --out-json data/lec4_slides.json \
  --render-dir KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/assets/lec04

# 第三步：三层容错拉取完整课堂原声转录稿
knowscribe fetch-transcript \
  --url "https://www.youtube.com/watch?v=FcpIul7rAEE" \
  --work-dir data/lec4_audio \
  --out-json data/lec4_transcript.json

# 第四步：校验讲义与视频是否属于同一学期和同一讲！
knowscribe verify-alignment \
  --slides-json data/lec4_slides.json \
  --transcript-json data/lec4_transcript.json \
  --slides-hint "deeprlcourse-sp26/lec-4.pdf"

# 第五步：按领域模板生成自然人类流深度笔记，直接写入 Obsidian
knowscribe synthesize \
  --profile profiles/academic_math.yaml \
  --slides-json data/lec4_slides.json \
  --transcript-json data/lec4_transcript.json \
  --out KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/04_RL_Basics.md \
  --memory KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/course_memory.json \
  --assets-prefix assets/lec04
```

<details>
<summary>📋 全部 CLI 子命令速查</summary>

| 命令 | 功能说明 |
| :--- | :--- |
| `knowscribe init-vault --vault <dir>` | 初始化带标准英文领域目录的 Obsidian Vault |
| `knowscribe crawl --url <url> --out <json>` | 爬取课程官网 Slides、习题课、作业与视频列表 |
| `knowscribe extract-slides --pdf <pdf> --out-json <json> --render-dir <dir>` | 提取 PDF 文本并高清渲染 PNG（`pypdfium2`） |
| `knowscribe fetch-transcript --url <url> --work-dir <dir> --out-json <json>` | 三层容错字幕/纯音频 ASR 抓取（支持 `--cookies-from-browser`） |
| `knowscribe verify-alignment --slides-json <json> --transcript-json <json>` | 自动校验讲义与视频的学期一致性及关键词重合度 |
| `knowscribe keyframe --video <mp4> --timestamp <sec> --out <png>` | 在语义锚点时间窗内挑选最清晰无模糊的视频关键帧 |
| `knowscribe synthesize --profile <yaml> ...` | 两阶段人类流深度写作并更新 `course_memory.json` |

</details>

### 4. 运行单元测试

```bash
python -m unittest discover -s tests -v
```

---

## 🗺 开发路线图

- [x] **v0.1.0** — 核心模块化流水线（官网发现、三层音频兜底、材料-视频对齐校验、清晰度优选抽帧、两阶段人类流写作、跨集记忆）+ 5 套领域模板 + CS 285 Spring 2026 第 1～5 讲 Showcase
- [ ] **v0.2.0** — 自动化多模态 VLM 读图链路（将渲染公式页与实操关键帧直接接入视觉大模型核验后再写作）
- [ ] **v0.3.0** — YouTube 播放列表 / B站多P 合集批量排队 + 自动聚合生成整课总览与知识图谱
- [ ] **v0.4.0** — 极简本地 Web 控制台（选模板、贴链接、看进度）+ Agent Skill / MCP Server 接入
- [ ] **多领域实测 Showcase** — 补充无 Slides 视频案例：健身生物力学（正误对比帧）、金融 K线因果链、乐理五线谱笔记

---

## 🤝 参与贡献与致谢

- 行文与教学深度受 [Hidden-Hyperparameter/RL-notes](https://github.com/Hidden-Hyperparameter/RL-notes) 以及 Sergey Levine 教授的 UC Berkeley CS 185/285 课程启发。
- 欢迎任何形式的 PR 与 Issue——尤其是贡献新的 **领域专家模板（`profiles/*.yaml`）**！详见 [CONTRIBUTING.md](CONTRIBUTING.md)。

## 📄 开源协议

基于 [MIT License](LICENSE) 开源。如果 KnowScribe 帮你真正啃下了一门硬核课程，欢迎点一颗 ⭐ 支持！
