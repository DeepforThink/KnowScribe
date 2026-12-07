---
title: "Lecture 25: Challenges and Open Problems in Deep RL"
course: "UC Berkeley CS 185/285: Deep Reinforcement Learning (Spring 2026)"
instructor: "Sergey Levine"
sources:
  - "Official Slides (Spring 2026): https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/slides/lec-25.pdf"
  - "Official Video (Spring 2026): https://www.youtube.com/watch?v=TjnD0sY4e0Y"
tags:
  - cs285
  - reinforcement-learning
  - open-problems
  - real-world-rl
  - foundation-models
  - embodied-ai
---

# Lecture 25: Challenges and Open Problems

Course Hub: [[00_CS285_Course_Overview]] · Prev: [[24_Multi_Task_and_Hierarchical_RL]]

走完前面 24 讲的漫长旅程，先回头看一眼整门课拼出来的学习控制与强化学习全景图：从基于数据的 Imitation Learning、到反推奖励的 Inverse RL、概率推断视角的 Control as Inference、三大经典无模型流派（Policy Gradients / TRPO / PPO、Actor-Critic / SAC、Deep Q-Learning）、再到 Model-Based RL、Offline RL 与无监督探索技能学习——所有模块严丝合缝地咬合在一张网里。

![[assets/lec25/slide_03.png]]

最后一讲不再推导新算法，而是借着三个逐层递进的宏大视角，冷静盘点在 2026 年的今天：**深度 RL 到底已经解决了什么、还卡在哪些硬骨头上，以及为什么强化学习可能是通往通用智能不可或缺的底层拼图。**

## Perspective 1: RL as an Engineering Tool (“Anything You Can Simulate, You Can Control”)

如果把如今工业界真正跑在生产线上的 RL 系统拉出来盘点，你会发现**绝大多数成功案例背后都共享着同一条铁律：只要你能仿真它，你就能用 RL 控制它。**

传统控制工程的三步法是 `characterize（建模辨识）→ simulate（写仿真器）→ control（手推控制器）`；现代深度 RL 只是把最后一步换成了 `run RL`——把它当成一个极其强大的**反演引擎（inversion engine）**：你只要把正向物理规律或规则写进仿真器里，RL 就能自动帮你反演出最优控制策略。
- **AlphaGo**：围棋规则本身就是零误差的完美仿真器；
- **Sim-to-Real 机器人运动控制**（如 Rudin et al., 2022 的四足越野）：在 GPU 并行物理仿真器里跑上亿步域随机化训练，直接零样本迁移到真实机器狗；
- **甚至连前沿大语言模型的推理 RL（RLVR — RL with Verifiable Rewards）也不例外！** Sergey 在 Spring 2026 课上精准点破了一点：当下大热的数学/代码推理 LLM RL（靠验证脚本输出 `+1 / 0` 二值奖励），本质上依然是在一个规则封闭的**“仿真器”**里刷题！从“靠可验证脚本刷题”到“在真实开放世界里与人类做多轮复杂交互、处理不可验证的模糊任务”，中间横亘着一道**巨大的鸿沟（enormous gulf）**。

这种工程范式非常实用，但它的死穴也一目了然：**只要你写不出高保真仿真器，这套玩法就立刻停摆。**

## Perspective 2: RL and the Real World (Moravec’s Paradox & “Hard” Universes)

为什么在围棋和数学竞赛上 AI 早已碾压人类，却连在杂乱的陌生厨房里安全端起一杯水、或者在突发意外中随机应变都举步维艰？这就撞上了人工智能史上著名的 **Moravec’s Paradox（莫拉维克悖论）**：人类引以为傲的高等抽象推理（下棋、微积分）不过是几万年才演化出的“新把戏”，反而容易被机器攻克；而四岁小孩毫不费力的感知、抓取、行走与常识应变，背后是数亿年演化打磨出的最难工程问题。

Sergey 给出了一个极其敏锐的重新解读：**莫拉维克悖论看似是在讲 AI，其实是在讲物理宇宙的本质——“简单宇宙”与“困难宇宙”的分野！**

![[assets/lec25/slide_26.png]]

| Dimension | “Easy” Universes | “Hard” Universes |
| :--- | :--- | :--- |
| **Success Criterion** | High reward（追求极致 **optimal control**） | “Survival”（复杂环境下可靠的 **good enough control**） |
| **World Structure** | 封闭世界，物理/游戏规则完全已知 | 开放世界，规则未知且不断演化，一切必须从数据中学 |
| **Simulation** | 廉价、海量并行仿真 | **无法仿真**（因为根本写不出完整世界规则） |
| **Core Bottleneck** | 算法能否把目标函数**优化（optimize）**到极致 | 系统能否在意外中**泛化与自适应（generalize & adapt）** |

回想人类面对突发状况的能力：几乎没有外部监督、必须自己摸索解法、且必须在找到解法前“先活下来”——**原则上，RL 是唯一能解决这种开放世界自主适应问题的框架，但学术界过去十几年却极少真正研究这种设定**，反而一直在封闭的“简单宇宙”基准里卷优化分数！

一旦真正步入真实世界（Sergey 强调这绝不只是机器人问题——机器人只是因为像人类一样具身，最直观地暴露了真实世界的约束），五个绕不开的硬核开放问题立刻浮出水面：
1. **Generalization from Prior Data**：如何利用海量历史交互数据实现跨场景、跨物体、跨任务的泛化？（例如直接用真实机器人海量数据训出的具身基础模型，如 $\pi_0$ / `pi.website`）；
2. **Autonomous Continual / Lifelong Learning**：真实世界里没有人帮你每 100 步按一次“Reset 键”！如何实现无人工干预的**免重置持续学习（Reset-Free RL）**（如 Gupta et al., 2021 通过多任务循环把一个任务的终点变成另一个任务的起点，让灵巧手在真机上全自动连续练功）；
3. **Reward Specification**：怎么自然、安全、无漏洞地告诉 RL 智能体我们到底想要什么，而不被它钻奖励黑客（reward hacking）的空子？
4. **Bootstrapping Exploration with Prior Experience**：不再从零随机乱撞，而是像人类看懂 *Montezuma's Revenge* 的钥匙与骷髅一样，用先验世界知识引导高效探索；
5. **Robustness Under Non-Stationarity**：当真实世界本身在智能体周围持续变化时，如何保持鲁棒与在线自适应？

真实世界有一个仿真器永远比不了的天然优势：**真实世界“自己仿真自己”（simulates itself）——零 Sim-to-Real Gap，零训练-测试错配！** 只是要在真机安全、样本效率和无重置约束下把 RL 跑通，依然是当前最前沿的无人区。

## Perspective 3: RL as “Universal” Learning & Scaling Laws

过去十年深度学习的胜利法则（Scaling Laws）无比简单粗暴：**大模型 + 大数据**。为了打破人工标注的瓶颈，无监督预训练（如在“互联网垃圾堆”上做下一个词预测的 LLM）把监督成本压到了极致——但也正因为预训练数据里良莠不齐，才让“如何写 Prompt 把好能力诱发出来”变成了一门玄学。

此时不妨退后一步，借神经科学家 **Daniel Wolpert** 的名言重审整个机器学习的目的：
> *"We have a brain for one reason and one reason only — that's to produce adaptable and complex movements."*

Sergey 把这句话翻译成人工智能的第一性原理：**“我们需要机器学习的唯一目的，就是为了做出自适应的复杂决策（adaptable and complex decisions）。”** 哪怕是一个看似静态的图像分类标签，它本身毫无意义——真正有意义的是下游拿这个标签去做的**决策及其后果**（是给相册打标签，还是触发保护区濒危动物警报？）。

沿着这条思路，**离线/数据驱动强化学习正是把“廉价海量历史数据”转化为“通用决策智能”的终极配方（The Universal Recipe）**：
- **海量廉价、质量参差不齐的历史交互数据** $\to$ 告诉智能体**世界是如何运转的（dynamics & what is possible）**；
- **少量精准监督 / 奖励信号** $\to$ 告诉智能体**当前任务是什么（what is desirable）**；
- 中间通过 **World Models、Goal-Conditioned RL、Self-Supervised Skill Discovery、Offline RL** 提炼出最强基础决策模型，下游新任务只需极少交互即可快速上线！

### Bridging RL & LLMs: “Model-Based” RL on Imagined Conversations

这一配方绝不只适用于机械臂。Sergey 举了一个极其启发性的 LLM 案例（Hong, Levine & Dragan, 2023 — *Zero-Shot Goal-Directed Dialogue via RL on Imagined Conversations*）：假设你想让对话模型“教会用户什么是 Behavioral Cloning，且善于提澄清性问题”。直接靠提示词让 LLM 扮演好老师很难，但让 LLM **模拟普通师生之间“合理但不一定最优”的多轮对话（synthetic human simulator）却极其容易**！
于是先用 LLM 低成本生成海量*合情合理（plausible）*的对话数据池，再用 **Value-Based Offline RL** 在这批数据里做动态规划，从“模型认为可能发生的交互”中反推出“为了达成教学目标最应该说的话”。这条洞见在 2026 年极具穿透力：**RL + LLM 最闪耀的舞台，正是那些“LLM 很容易模拟、却很难直接一次性做对”的长程决策任务**——让大模型不再只是机械模仿人类平均行为，而是真正运用它对人类行为规律的理解，主动谋划达成目标！

## What Is Still Missing & Parting Advice for RL Researchers

深度模型赋予了 RL 端到端处理复杂高维输入输出的能力，而 RL 赋予了深度模型关于因果后果和长期决策的推理能力。那么，距离真正的通用自主智能，我们还缺什么？关键在于**学习信号究竟从哪来**（呼应 Yann LeCun 著名的“蛋糕比喻”）：
- **自监督与世界模型（Self-supervised / Generative World Modeling）**：在拿到任何奖励之前，光靠预测未来就能从环境里榨出海量结构信息；
- **模仿与社会文化学习（Imitation & Understanding Other Agents）**：人类是群居动物，拥有文化与语言传承——绝大多数技能不是靠独自盲目试错重新发明的；
- **宏大的价值回传（The Giant Value Backup）**：只要有一个远方的 $+1$ 奖励，Bellman Backup 就能把信用沿着整条因果链一路传回起点；
- 最终答案不是四选一，而是**All of the above**——把预训练世界知识、人类示范先验与自主试错价值回传彻底融合。

课程尾声，Sergey 留给所有想在 RL 领域做研究的同学四句极其真诚的忠告：
1. **Pick the right problems**：永远先问“如果这件事做成了，它真的能解决一个重要问题吗？”——**面对不确定性保持乐观（Optimism in the Face of Uncertainty）不仅是好算法，也是极佳的科研选题策略！**
2. **Don’t be afraid to change the problem statement**：真正的大挑战（如真实世界泛化、无重置持续学习）绝不可能靠在老旧 benchmark 上刷高 0.5% 解决；
3. **Applications matter**：RL 领域历来容易沉迷纯玩具问题，但把算法扔进泥泞真实的现实应用，往往最能赤裸裸地暴露出我们到底漏掉了什么关键拼图；
4. **Think big and start small**：眼光瞄准终极开放问题，动手从最小、最锋利的切入点开始验证。
