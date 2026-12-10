<div align="center">

# KnowScribe

### 把系列知识视频与官方讲义，沉淀为教材级深度知识库 —— 一键导出至主流笔记软件

<p align="center">
  <a href="README.md">English</a> | <strong>简体中文</strong>
</p>

<p align="center">
  <a href="https://github.com/DeepforThink/KnowScribe/stargazers"><img src="https://img.shields.io/github/stars/DeepforThink/KnowScribe?style=flat-square&color=f59e0b" alt="GitHub Stars"></a>
  <a href="LICENSE"><img src="https://img.shields.io/github/license/DeepforThink/KnowScribe?style=flat-square&color=3b82f6" alt="MIT License"></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776ab?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/多软件导出-Obsidian%20%7C%20Notion%20%7C%20Logseq%20%7C%20思源笔记%20%7C%20语雀%20%7C%20Anki%20%7C%20脑图-7c3aed?style=flat-square" alt="多软件导出">
  <img src="https://img.shields.io/badge/领域模板-12%20套内置学科-10b981?style=flat-square" alt="12 套领域模板">
  <img src="https://img.shields.io/badge/一键部署-Docker%20%7C%20Render%20%7C%20Web%20Studio-0ea5e9?style=flat-square" alt="一键部署">
  <img src="https://img.shields.io/badge/Agent%20Skill-v2.0%20Antigravity%20%7C%20Claude%20Code%20%7C%20Cursor-8b5cf6?style=flat-square" alt="Agent Skill v2.0">
</p>

<p align="center">
  <em>不是又一个“省流（TL;DR）”视频总结工具。</em><br/>
  <strong>KnowScribe</strong> 是一个本地优先、多模态、反 AI 味的<strong>「视频课程 → 教材级知识库」</strong>引擎：融合官方讲义、100% 原始音频精听、清晰度优选实拍关键帧与点击直达原视频秒数的 <code>?t=秒数</code> 跳转链接，原生写作于本地 Markdown，并支持一条命令导出至 <strong>Obsidian、Notion、Logseq、思源笔记、语雀、飞书、Anki 与 XMind/Markmap 思维导图</strong>。
</p>

<p align="center">
  <a href="#-内置三大真实-showcase93-期视频--235-张核验配图">真实案例展示</a> •
  <a href="#-为什么做-knowscribe">核心理念</a> •
  <a href="#-多软件生态与一键导出">多软件接入</a> •
  <a href="#-ai-编程助手开箱即用agent-skill">Agent Skill</a> •
  <a href="#-系统架构">系统架构</a> •
  <a href="#-快速开始">快速开始</a> •
  <a href="#-开发路线图">路线图</a>
</p>

</div>

---

## 📚 内置三大真实 Showcase（93 期视频 · 235 张核验配图）

克隆本仓库后，直接在 **Obsidian** 中选择「打开本地仓库」打开 [`KnowledgeVault/`](KnowledgeVault/) 即可立即体验三大跨领域真实知识库；也可以用一行 `knowscribe export` 立刻转换进 **Notion / Logseq / 思源笔记 / 语雀 / 飞书 / Anki / 脑图**！

| 实测案例 | 领域与视频形态 | 收录体量 | 核心亮点 | 导航入口 |
| :--- | :--- | :--- | :--- | :--- |
| **1. UC Berkeley CS 185/285 (Spring 2026)** | 深度强化学习与具身智能（官网有 PDF 讲义，**零视频下载**） | **25 / 25 全课完整讲** · 748 页官方 PDF 讲义 · 63 张高清裁剪矢量图 | 全程无跳步公式推导（Flow Matching、$\pi_0$、PPO、Control as Inference、GRPO/DPO、CQL/IQL、RL 理论）、课堂 Q&A 与全课统一符号表 | [00_CS285_Course_Overview.md](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/00_CS285_Course_Overview.md) |
| **2. 好人松松（B站全频道）** | 循证健身、生活化饮食与三维解剖（16:9 B站长课，**无外挂字幕**） | **12 / 12 全部视频**（~12h 10m，100% 原声精听）· 88 张核验图解 · 134 处 `[▶ MM:SS]` 直达链接 | 三大模块贯通（训练分化与免费表格、食堂外卖减脂与 1h50m 饮食手册、5 集解剖完全手册含力臂/力矩曲线与课后自测） | [00_Haoren_Songsong_Course_Overview.md](KnowledgeVault/Fitness/Haoren-Songsong-Fitness/00_Haoren_Songsong_Course_Overview.md) |
| **3. 谭成义（核心训练教学全集）** | 自然健美动作生物力学与关节康复（9:16 竖屏健身房实拍，**多视频跨期去重**） | **56 期核心教学**融合为 **7 篇体系手册**（~15h）· 84 张实拍核验帧 · 174 处 `[▶ MM:SS]` 直达链接 | 从 207 条投稿严格剔除 124 条 Vlog/备赛，按背/胸/肩/腿臀/手臂腹肌/关节康复/分化逻辑去重成书，含正误实拍对照，零 AI 转述腔 | [00_Tan_Chengyi_Training_Overview.md](KnowledgeVault/Fitness/Tan-Chengyi-Biomechanics/00_Tan_Chengyi_Training_Overview.md) |

### 🖼️ 实拍与图解效果画廊（直接取自仓库内 `KnowledgeVault/`）

#### 1）官网讲义型高校大课 —— UC Berkeley CS 285（Spring 2026 全 25 讲）
<table>
<tr>
<td align="center" width="50%">
<img src="KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/assets/lec03/slide_18.png" alt="pi0 架构图" /><br/>
<sub><a href="KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/03_Behavioral_Cloning_Part2.md">Lecture 3</a>：π₀ 预训练 VLM + Flow Matching Action Expert</sub>
</td>
<td align="center" width="50%">
<img src="KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/assets/lec04/slide_36.png" alt="RL 样本效率光谱" /><br/>
<sub><a href="KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/04_RL_Basics.md">Lecture 4</a>：Off-Policy 与 On-Policy 样本效率光谱</sub>
</td>
</tr>
</table>

#### 2）无字幕 16:9 体系长课 —— 好人松松（全频道 12/12 集）
<table>
<tr>
<td align="center" width="33%">
<img src="KnowledgeVault/Fitness/Haoren-Songsong-Fitness/assets/ep10/cable_vs_db_moment_arm.png" alt="龙门架与哑铃侧平举力臂对比" /><br/>
<sub><a href="KnowledgeVault/Fitness/Haoren-Songsong-Fitness/10_Anatomy_Ep3_Shoulder_Training.md">Ep 10 练肩</a> · <a href="https://www.bilibili.com/video/BV167LAzaE14/?t=2032">▶ 33:52</a> 龙门架 vs. 哑铃起始力臂对比</sub>
</td>
<td align="center" width="33%">
<img src="KnowledgeVault/Fitness/Haoren-Songsong-Fitness/assets/ep12/elbow_angle_torque_curve.png" alt="关节角度与肌群力矩曲线" /><br/>
<sub><a href="KnowledgeVault/Fitness/Haoren-Songsong-Fitness/12_Anatomy_Ep5_Arms_and_Abs.md">Ep 12 手臂与腹肌</a> · <a href="https://www.bilibili.com/video/BV1X1Lj66ENe/?t=2560">▶ 42:40</a> 关节角度–肌群力矩曲线</sub>
</td>
<td align="center" width="33%">
<img src="KnowledgeVault/Fitness/Haoren-Songsong-Fitness/assets/ep05/02_macro_quota_table.png" alt="增肌减脂碳蛋脂配额表" /><br/>
<sub><a href="KnowledgeVault/Fitness/Haoren-Songsong-Fitness/05_Beginner_Nutrition_Complete_Handbook.md">Ep 05 饮食完全手册</a> · <a href="https://www.bilibili.com/video/BV1yX4y1q7LP/?t=6564">▶ 1:49:24</a> 增肌/减脂经验碳蛋脂配额表</sub>
</td>
</tr>
</table>

#### 3）9:16 健身房实拍正误对比 —— 谭成义（56 期核心教学 → 7 篇体系手册）
<table>
<tr>
<td align="center" width="25%">
<img src="KnowledgeVault/Fitness/Tan-Chengyi-Biomechanics/assets/lat_pulldown/wide_wrong_trap_compensation.png" width="200" alt="错误宽距高位下拉" /><br/>
<sub>❌ <a href="https://www.bilibili.com/video/BV14QKF6FEkP/?t=182">▶ 03:02</a> 握宽贪深导致肩前翻、上斜方接管</sub>
</td>
<td align="center" width="25%">
<img src="KnowledgeVault/Fitness/Tan-Chengyi-Biomechanics/assets/lat_pulldown/wide_right_bottom_chin.png" width="200" alt="正确宽距高位下拉" /><br/>
<sub>✅ <a href="https://www.bilibili.com/video/BV14QKF6FEkP/?t=382">▶ 06:22</a> 下拉至嘴/下巴高度即止，上背外沿充血</sub>
</td>
<td align="center" width="25%">
<img src="KnowledgeVault/Fitness/Tan-Chengyi-Biomechanics/assets/ch02_chest/pecdeck_wrong_elbow_bend.png" width="200" alt="错误蝴蝶机夹胸" /><br/>
<sub>❌ <a href="https://www.bilibili.com/video/BV1PcNQ6AE3f/?t=415">▶ 06:55</a> 夹胸屈肘角度塌陷退化为推胸</sub>
</td>
<td align="center" width="25%">
<img src="KnowledgeVault/Fitness/Tan-Chengyi-Biomechanics/assets/ch02_chest/pecdeck_right_form.png" width="200" alt="正确蝴蝶机夹胸" /><br/>
<sub>✅ <a href="https://www.bilibili.com/video/BV1PcNQ6AE3f/?t=335">▶ 05:35</a> 锁定肘角与肘窝朝前精准内收</sub>
</td>
</tr>
</table>

<details>
<summary>📖 展开浏览仓库内全部 44 篇完整笔记</summary>

- **UC Berkeley CS 285（25/25 讲）**：[总览](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/00_CS285_Course_Overview.md) · [01](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/01_Introduction.md) [02](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/02_Behavioral_Cloning_Part1.md) [03](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/03_Behavioral_Cloning_Part2.md) [04](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/04_RL_Basics.md) [05](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/05_Policy_Gradients.md) [06](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/06_Actor_Critic.md) [07](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/07_Value_Based_RL.md) [08](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/08_Q_Learning_in_Practice.md) [09](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/09_Off_Policy_Policy_Gradients.md) [10](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/10_Advanced_Policy_Gradients_TRPO_PPO.md) [11](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/11_Variational_Inference.md) [12](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/12_Variational_Inference_in_RL.md) [13](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/13_Control_as_Inference.md) [14](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/14_LLM_RL.md) [15](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/15_Model_Based_RL_Part1.md) [16](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/16_Model_Based_RL_Part2.md) [17](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/17_Offline_RL_Part1.md) [18](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/18_Offline_RL_Part2.md) [19](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/19_Exploration.md) [20](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/20_RL_Theory.md) [21](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/21_Midterm_Review_Part1.md) [22](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/22_Midterm_Review_Part2.md) [23](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/23_Advanced_Exploration_and_Skills.md) [24](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/24_Multi_Task_and_Hierarchical_RL.md) [25](KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL/25_Challenges_and_Open_Problems.md)
- **好人松松（12/12 集）**：[总览](KnowledgeVault/Fitness/Haoren-Songsong-Fitness/00_Haoren_Songsong_Course_Overview.md) · [01 训练总览](KnowledgeVault/Fitness/Haoren-Songsong-Fitness/01_Training_Overview_Split_Selection_Loading.md) · [02 训练完全手册](KnowledgeVault/Fitness/Haoren-Songsong-Fitness/02_Beginner_Training_Complete_Handbook.md) · [03 Excel 工具表](KnowledgeVault/Fitness/Haoren-Songsong-Fitness/03_Lifestyle_Diet_and_Training_Toolkit.md) · [04 减脂完全手册](KnowledgeVault/Fitness/Haoren-Songsong-Fitness/04_Beginner_Fat_Loss_Complete_Handbook.md) · [05 饮食完全手册](KnowledgeVault/Fitness/Haoren-Songsong-Fitness/05_Beginner_Nutrition_Complete_Handbook.md) · [06 食堂外卖实操](KnowledgeVault/Fitness/Haoren-Songsong-Fitness/06_Lifestyle_Fat_Loss_Canteen_and_Takeout.md) · [07 平台期 9 原因](KnowledgeVault/Fitness/Haoren-Songsong-Fitness/07_Fat_Loss_Plateau_9_Root_Causes.md) · [08 关节活动](KnowledgeVault/Fitness/Haoren-Songsong-Fitness/08_Anatomy_Ep1_Joint_Mechanics.md) · [09 练胸](KnowledgeVault/Fitness/Haoren-Songsong-Fitness/09_Anatomy_Ep2_Chest_Training.md) · [10 练肩](KnowledgeVault/Fitness/Haoren-Songsong-Fitness/10_Anatomy_Ep3_Shoulder_Training.md) · [11 练背](KnowledgeVault/Fitness/Haoren-Songsong-Fitness/11_Anatomy_Ep4_Back_Training.md) · [12 手臂与腹肌](KnowledgeVault/Fitness/Haoren-Songsong-Fitness/12_Anatomy_Ep5_Arms_and_Abs.md)
- **谭成义（56 期 → 7 篇手册）**：[总览](KnowledgeVault/Fitness/Tan-Chengyi-Biomechanics/00_Tan_Chengyi_Training_Overview.md) · [01 背部](KnowledgeVault/Fitness/Tan-Chengyi-Biomechanics/01_Back_Training_Mastery.md) · [02 胸部](KnowledgeVault/Fitness/Tan-Chengyi-Biomechanics/02_Chest_Training_Mastery.md) · [03 肩部](KnowledgeVault/Fitness/Tan-Chengyi-Biomechanics/03_Shoulder_Training_Mastery.md) · [04 腿臀](KnowledgeVault/Fitness/Tan-Chengyi-Biomechanics/04_Legs_and_Glutes_Mastery.md) · [05 手臂与腹肌](KnowledgeVault/Fitness/Tan-Chengyi-Biomechanics/05_Arms_and_Abs_Mastery.md) · [06 关节康复与体态](KnowledgeVault/Fitness/Tan-Chengyi-Biomechanics/06_Joint_Rehab_Posture_and_Recovery.md) · [07 分化与训练逻辑](KnowledgeVault/Fitness/Tan-Chengyi-Biomechanics/07_Training_Splits_and_Programming_Logic.md)

</details>

---

## 💡 为什么做 KnowScribe？

市面上绝大多数 AI 视频总结工具都在优化**“省流”**（“30 秒看完、不用看视频”），这在真正啃硬核课程时往往把最关键的推导、反例、动作细节和老师口头直觉全切掉了。

| 对比维度 | 常规“省流型” AI 总结工具 | **KnowScribe** |
| :--- | :--- | :--- |
| **核心目标** | 30 秒省流（“少看视频”） | **真正学懂（“沉淀一本可反复查阅的个人教材”）** |
| **双模态自适应流水线** | 只能盲吞外挂字幕 | **讲义型课程**（零视频下载，矢量 PDF 高清渲染）**+ 实拍无字幕视频**（100% 音频精听 + 清晰度优选抽帧） |
| **版本对齐校验** | 给啥链接就瞎总结 | **内置 `verify-alignment`**：自动拦截“新讲义配旧年份视频”的学期错位 |
| **视觉溯源与跳转** | 贴几张模糊装饰图 | 人工/视觉核验图解与 **❌/✅ 正误动作对比帧**，**每张图下方附带 `[▶ MM:SS](...?t=秒数)` 一键跳回原视频讲解秒数** |
| **反 AI 腔行文** | 满屏“本视频介绍了 / XX强调 / XX给出” | **直接客观的学科教材文风**：来源归属只放 Frontmatter，正文零转述腔 |
| **多期频道去重** | 50 期视频生成 50 份重复碎片 | **跨视频主题融合**：自动剔除 Vlog，按模块去重整合为体系化手册 |
| **软件生态** | 锁死在第三方网页端 | **本地 Markdown + 一键导出**至 Obsidian、Notion、Logseq、思源笔记、语雀、飞书、Anki 与思维导图 |

---

## 🔌 多软件生态与一键导出

KnowScribe 以本地开放的 Obsidian Markdown 作为**唯一事实源（Single Source of Truth）**，同时内置 **6 大开箱即用的跨软件导出适配器**（零重型依赖，支持 `knowscribe export` 离线转换包与 `knowscribe sync` API 直推）：

| 目标笔记 / 总结软件 | CLI 参数 (`--to`) | 接入方式 | 自动完成的格式转换 |
| :--- | :---: | :--- | :--- |
| **Obsidian** | 原生 (`init-vault`) | 直接作为本地 Vault 打开 | `![[assets/...\|width]]`、双链 `[[wikilinks]]`、Callout、Mermaid、LaTeX、`.obsidian/app.json` |
| **Notion** | `notion` | 离线导入包 **+ REST API 直推 (`knowscribe sync`)** | 自动转换相对路径图片、Callout 转引用块、Frontmatter 转顶部信息条；可选直推 Notion 页面（支持标题/公式块/Mermaid/跳转链接） |
| **Logseq** | `logseq` | 开箱即用图谱目录（`pages/` + `assets/`） | YAML 自动转为 `key:: value` 页面属性、正文转为大纲缩进块、图片重写为 `![](../assets/...)`、保留 `[[Page]]` 双向链接 |
| **思源笔记 (SiYuan)** | `siyuan` | 离线导入目录 **+ 本地内核 HTTP API 直推 (`knowscribe sync`)** | 生成符合「导入 → Markdown 目录」规范的资源包，或通过 `http://127.0.0.1:6806/api/filetree/createDocWithMd` 一键写入指定笔记本 |
| **语雀 / 飞书文档 / Typora / Joplin / GitHub** | `markdown` / `yuque` / `feishu` / `github` | 标准 CommonMark / GFM 目录包 | 去除 Obsidian 私有语法，生成标准相对路径图片（GitHub 模式保留宽度 `<img width="...">`）与相对 `.md` 链接，完整保留 `[▶ MM:SS]` 视频跳转 |
| **Anki 记忆卡片** | `anki` | UTF-8 `.tsv` 牌组（Anki 直接 `文件 → 导入`） | 自动提取核心概念卡与 ❌/✅ 正误诊断卡，LaTeX 自动转 Anki MathJax `\(...\)` 并保留标签与视频跳转链接 |
| **XMind / Markmap 思维导图** | `mindmap` | 大纲 `.md` **+ 独立交互式 `.html` 脑图** | 提取整套课程/手册的层级骨架，既可直接导入 XMind，也可双击 `.html` 在浏览器零安装交互浏览 |

```bash
# 一键导出任意课程或笔记到 Notion / Logseq / 思源笔记 / 语雀 / 飞书 / Anki / 脑图：
knowscribe export KnowledgeVault/Fitness/Tan-Chengyi-Biomechanics --to notion --out exports/notion
knowscribe export KnowledgeVault/Fitness/Haoren-Songsong-Fitness --to logseq --out exports/logseq
knowscribe export KnowledgeVault/Fitness/Haoren-Songsong-Fitness --to siyuan --out exports/siyuan
knowscribe export KnowledgeVault/AI-Embodied-Intelligence/CS285-DeepRL --to anki --out exports/anki
knowscribe export KnowledgeVault/Fitness/Tan-Chengyi-Biomechanics --to mindmap --out exports/mindmap

# 或者一条命令同时生成全部 6 种软件格式：
knowscribe export KnowledgeVault/Fitness/Tan-Chengyi-Biomechanics --to all --out exports/all

# 可选：配置 .env 后直接 API 推送到 Notion 或本地运行中的思源笔记
knowscribe sync --note KnowledgeVault/Fitness/Tan-Chengyi-Biomechanics/01_Back_Training_Mastery.md --to notion
knowscribe sync --note KnowledgeVault/Fitness/Tan-Chengyi-Biomechanics/01_Back_Training_Mastery.md --to siyuan
```

---

## 🤖 AI 编程助手开箱即用（Agent Skill v2.0）

KnowScribe 的通用技能包（[`skills/knowscribe/SKILL.md`](skills/knowscribe/SKILL.md)）吸收了开源社区最成熟的四大知识沉淀范式——**Obsidian 官方 Skills**（Bases 兼容 YAML 属性）、**Karpathy LLM-Wiki / `claude-obsidian`**（跨视频滚雪球式概念图谱 + `wiki_log.md`）、**Fabric（`extract_wisdom`）**与 **费曼主动回忆法**，内置 **4 种可切换总结模式**（`--mode textbook | wisdom | wiki-ingest | feynman`）：

```bash
# 一键自动安装到本机已有的 Antigravity / Claude Code / Codex：
bash scripts/install-skill.sh
```

| 总结模式 (`--mode`) | 吸收方法论 | 最适用场景 |
| :--- | :--- | :--- |
| `textbook` *(默认)* | Berkeley CS 285 `RL-notes` | 大学课程、解剖力学、源码拆解——零跳步推导与深度手册 |
| `wisdom` | Daniel Miessler Fabric (`extract_wisdom`) | 播客、人物访谈、演讲——凝练论点、反常识洞察、可执行习惯与引用书单 |
| `wiki-ingest` | Karpathy LLM-Wiki / `claude-obsidian` | 长期复利型第二大脑——自动融入既有概念节点、补齐双向链接并追加 `wiki_log.md` |
| `feynman` | 费曼学习法 + Anki 主动回忆 | 备考与快速内化——第一性原理心智模型、❌/✅ 误区对照表 + Anki 自测题 |

---

## 🏗 系统架构

```mermaid
flowchart LR
    subgraph Ingest["1. 官网优先多源接入"]
        A["课程官网 / Syllabus"] --> C["course_crawler.py"]
        B["YouTube / B站 / 本地视频"] --> D["media_fetcher.py<br/>(三层容错字幕/纯音频 ASR)"]
    end

    subgraph Percept["2. 多模态感知与一致性校验"]
        C --> E["slide_processor.py<br/>(PDF 文本 + 高清 PNG 渲染)"]
        D --> F["alignment.py<br/>(学期与核心词对齐检测)"]
        E --> F
        B --> G["keyframe_extractor.py<br/>(语义锚点清晰度优选抽帧)"]
    end

    subgraph Synth["3. 人类流深度写作"]
        F --> H["insight_miner.py<br/>(口头类比与课堂 Q&A)"]
        H --> I["note_writer.py<br/>(去转述腔 + ?t=秒数 跳转)"]
        G --> I
        P["profiles/*.yaml<br/>(可插拔领域专家模板)"] --> I
        M["course_memory.json<br/>(跨集符号表与概念记忆)"] <--> I
    end

    subgraph Export["4. 多软件生态一键导出"]
        I --> V["Obsidian Vault<br/>(本地事实源)"]
        V --> E1["Notion (导入包 + API)"]
        V --> E2["Logseq 图谱"]
        V --> E3["思源笔记 (导入包 + HTTP API)"]
        V --> E4["语雀 / 飞书 / GFM"]
        V --> E5["Anki 卡片 & 思维导图"]
    end
```

### 目录结构

```text
KnowScribe/
├── knowscribe/
│   ├── cli.py                        # 统一命令行入口（9 个子命令）
│   ├── ingestors/                    # course_crawler / media_fetcher / alignment
│   ├── perception/                   # slide_processor (pypdfium2) / keyframe_extractor (imageio-ffmpeg)
│   ├── synthesis/                    # insight_miner / note_writer / course_memory
│   └── exporters/                    # obsidian / notion / logseq / siyuan / anki / mindmap / markdown_standard / registry
├── profiles/                         # 5 套社区可扩展 YAML 领域模板（数理 / 代码 / 健身 / 金融 / 乐理）
├── skills/knowscribe/SKILL.md        # AI 编程助手通用开箱即用 Skill
├── KnowledgeVault/                   # 三大完整真实案例库（CS 285 · 好人松松 · 谭成义）
└── tests/                            # 自动化单元测试
```

---

## 🧩 12 套内置领域专家模板

不同学科的“本质”与“关键画面”截然不同。无需改动一行代码，直接选择或扩展 [`profiles/`](profiles/) 下的 YAML 模板：

| 分类 | 模板文件 | 视觉关注重点 | 严禁跳过的领域底线细节 |
| :--- | :--- | :--- | :--- |
| **数理 AI** | [`academic_math.yaml`](profiles/academic_math.yaml) | 推导板书、架构图、实验曲线 | 无跳步推导、统一符号表、隐藏假设与记号歧义 |
| **代码工程** | [`code_engineering.yaml`](profiles/code_engineering.yaml) | 系统架构、张量 Shape、Debug 现场 | 模块抽象边界、关键参数默认值、可复现命令与坑点 |
| **硬件电路** | [`hardware_electronics.yaml`](profiles/hardware_electronics.yaml) | 原理图、引脚定义、示波器波形 | 精确电压/电流/频率单位、逻辑电平、上拉电阻与防烧板警示 |
| **健身动作** | [`fitness_biomechanics.yaml`](profiles/fitness_biomechanics.yaml) | 3D 解剖、力矩曲线、**正误对比帧** | 阻力力臂、发力 Cue、代偿机理、`?t=秒数` 跳转与零转述腔 |
| **临床医学** | [`medicine_clinical.yaml`](profiles/medicine_clinical.yaml) | 病理生理通路、影像/心电图、分诊树 | 病因→机制→症状级联、鉴别诊断、危急红旗征与循证分级 |
| **金融投资** | [`finance_investing.yaml`](profiles/finance_investing.yaml) | K线量价形态、财报表格、周期曲线 | 底层因果传导链、严分 `[事实]` 与 `[观点]`、失效边界 |
| **法学判例** | [`law_jurisprudence.yaml`](profiles/law_jurisprudence.yaml) | 法条修订对照、权责关系图、诉讼时间线 | IRAC/FIRAC 构成要件、精确法条引用、法域边界与抗辩观点 |
| **历史人文** | [`history_humanities.yaml`](profiles/history_humanities.yaml) | 历史疆域地图、时间轴、一手史料 | 多方博弈动机矩阵、共识史实 vs. 史学流派争议 |
| **外语学习** | [`language_learning.yaml`](profiles/language_learning.yaml) | 发音口型/音标/音调曲线、句式对照 | 词义细微辨析、口语/职场/书面语域、中式误译 vs. 地道表达 |
| **乐理和声** | [`music_theory.yaml`](profiles/music_theory.yaml) | 五线谱、钢琴键位/指板、五度圈 | 罗马数字级数 + 具体音名双标、声部进行与听觉张力 |
| **视觉设计** | [`design_visual_arts.yaml`](profiles/design_visual_arts.yaml) | 布光图、调色节点、**前后对比帧** | 焦段/光比/对比度/栅格参数，严禁“高级感/质感拉满”空话 |
| **科学烹饪** | [`cooking_culinary.yaml`](profiles/cooking_culinary.yaml) | 火候成色、美拉德/乳化状态检查帧 | 精确克重/油温/比例、传热与化学原理、翻车补救方案 |

---

## 🚀 一键部署与快速开始

支持 **4 种零门槛部署方式**（零 Node/前端编译依赖、零 Homebrew、零 Poppler）：

| 部署方式 | 一键命令 / 按钮 | 适用场景 |
| :--- | :--- | :--- |
| **1. 本机一键安装 + Web 控制台** | `bash scripts/install.sh && source .venv/bin/activate && knowscribe serve` | Mac / Linux / WSL 个人电脑，同时享受本地 Obsidian Vault + 视频抽帧 + `http://127.0.0.1:8765` Web Studio |
| **2. Docker Compose 一键部署** | `docker compose up -d` | 群晖/Unraid NAS、Linux 服务器或免配环境，启动即用 `http://localhost:8765` |
| **3. Render 一键云端部署** | [![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/DeepforThink/KnowScribe) | 2 分钟托管在线 Web Studio、知识库浏览与多软件一键打包导出（基于 [`render.yaml`](render.yaml)） |
| **4. AI 助手技能一键安装** | `bash scripts/install-skill.sh` | 自动将 KnowScribe Skill 装入 Antigravity / Claude Code / Codex |

### 本地一键启动（无需 API 密钥即可体验 Web Studio 与多软件导出）

```bash
git clone https://github.com/DeepforThink/KnowScribe.git
cd KnowScribe
bash scripts/install.sh

# 启动零依赖 Web 控制台（支持浏览器预览全部笔记、12套模板、课程爬虫与一键打包下载 6 种软件格式 ZIP）：
source .venv/bin/activate && knowscribe serve
```

### 命令行快捷示例

```bash
# 零 API 密钥立即体验：把仓库内置的谭成义 7 篇手册一键导出为 Notion / Logseq / 思源 / Anki / 脑图！
knowscribe export KnowledgeVault/Fitness/Tan-Chengyi-Biomechanics --to all --out ./exports/tan_demo

# 或针对任意大学课程运行完整流水线（支持 textbook / wisdom / wiki-ingest / feynman 四种模式）：
knowscribe crawl --url "https://rail.eecs.berkeley.edu/deeprlcourse-sp26/" --out data/manifest.json
knowscribe extract-slides --pdf data/lec-4.pdf --out-json data/lec4_slides.json --render-dir KnowledgeVault/assets/lec04
knowscribe fetch-transcript --url "https://www.youtube.com/watch?v=FcpIul7rAEE" --work-dir data/lec4_audio --out-json data/lec4_transcript.json
knowscribe verify-alignment --slides-json data/lec4_slides.json --transcript-json data/lec4_transcript.json --slides-hint "deeprlcourse-sp26/lec-4.pdf"
knowscribe synthesize --profile profiles/academic_math.yaml --mode textbook --slides-json data/lec4_slides.json --transcript-json data/lec4_transcript.json --out KnowledgeVault/04_RL_Basics.md --memory KnowledgeVault/course_memory.json --assets-prefix assets/lec04
```

<details>
<summary>📋 全部 CLI 子命令速查（10 个命令）</summary>

| 命令 | 功能说明 |
| :--- | :--- |
| `knowscribe serve [--vault <dir>] [--port 8765]` | 启动零依赖 Web Studio（知识库浏览 + 12 模板查阅 + 课程爬虫 + 多软件一键导出 ZIP） |
| `knowscribe init-vault --vault <dir>` | 初始化带标准英文领域目录的 Obsidian Vault |
| `knowscribe crawl --url <url> --out <json>` | 爬取课程官网 Slides、习题课、作业与视频列表 |
| `knowscribe extract-slides --pdf <pdf> --out-json <json> --render-dir <dir>` | 提取 PDF 文本并高清渲染 PNG（`pypdfium2`） |
| `knowscribe fetch-transcript --url <url> --work-dir <dir> --out-json <json>` | 三层容错字幕/纯音频 ASR 抓取（支持 `--cookies-from-browser`） |
| `knowscribe verify-alignment --slides-json <json> --transcript-json <json>` | 自动校验讲义与视频的学期一致性及关键词重合度 |
| `knowscribe keyframe --video <mp4> --timestamp <sec> --out <png>` | 在语义锚点时间窗内挑选最清晰无模糊的视频关键帧 |
| `knowscribe synthesize --profile <yaml> --mode <textbook\|wisdom\|wiki-ingest\|feynman> ...` | 两阶段人类流写作并更新 `course_memory.json` / `wiki_log.md` |
| `knowscribe export <source> --to <target> --out <dir>` | 一键导出至 `notion` / `logseq` / `siyuan` / `anki` / `mindmap` / `markdown` / `yuque` / `feishu` / `github` / `all` |
| `knowscribe sync --note <md> --to <notion\|siyuan>` | 通过 REST/HTTP API 将单篇笔记直推至 Notion 或本地思源笔记 |

</details>

### 4. 运行单元测试

```bash
python -m unittest discover -s tests -v
```

---

## 🗺 开发路线图

- [x] **v0.1.0** — 核心模块化流水线（官网发现、三层音频兜底、对齐校验、清晰度优选抽帧、两阶段人类流写作、跨集记忆）+ 5 套领域模板
- [x] **v0.2.0** — **三大全量实测 Showcase**（CS 285 25/25 全课、好人松松 12/12 全频道、谭成义 56 期 → 7 篇体系手册）+ **多软件生态一键导出引擎**（Obsidian / Notion / Logseq / 思源笔记 / 语雀 / 飞书 / Anki / 脑图）+ `?t=秒数` 视频跳转链接 + 通用 AI Agent Skill (`SKILL.md`)
- [x] **v0.3.0** — **12 套内置领域模板** + **4 种总结模式**（`textbook` / Fabric `wisdom` / Karpathy `wiki-ingest` / `feynman`）+ **Agent Skill v2.0** + **一键部署体系**（零依赖 Web Studio `knowscribe serve`、`Dockerfile` + `docker-compose.yml`、Render 云端蓝图与一键安装脚本）
- [ ] **v0.4.0** — 全自动多模态 VLM 视觉批处理管线 + 原生 MCP Server 封装
- [ ] **社区多领域案例库** — 金融 K线因果链与乐理五线谱笔记（欢迎提交 PR！）

---

## 🤝 参与贡献与致谢

- 行文与教学深度受 [Hidden-Hyperparameter/RL-notes](https://github.com/Hidden-Hyperparameter/RL-notes) 以及 Sergey Levine 教授的 UC Berkeley CS 185/285 课程启发。
- 欢迎任何形式的 PR 与 Issue——尤其是贡献新的 **领域模板（`profiles/*.yaml`）** 与 **笔记软件适配器（`knowscribe/exporters/`）**！详见 [CONTRIBUTING.md](CONTRIBUTING.md)。

## 📄 开源协议

基于 [MIT License](LICENSE) 开源。如果 KnowScribe 帮你真正啃下了一门硬核课程或搭建了自己的深度知识库，欢迎点一颗 ⭐ 支持！
