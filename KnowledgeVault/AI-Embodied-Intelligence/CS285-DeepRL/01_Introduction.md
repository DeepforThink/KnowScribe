---
title: "Lecture 1: Introduction to Deep Reinforcement Learning"
course: "UC Berkeley CS 185/285: Deep Reinforcement Learning"
instructor: "Sergey Levine"
sources:
  - "Official Slides (Spring 2026): https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/slides/lec-1.pdf"
  - "Official Video (Spring 2026): https://www.youtube.com/watch?v=DD8APgTEix4"
tags:
  - cs285
  - reinforcement-learning
  - embodied-ai
---

# Lecture 1: Introduction to Deep Reinforcement Learning

Course Hub: [[00_CS285_Course_Overview]] · Next: [[02_Behavioral_Cloning_Part1]]

## What Makes Reinforcement Learning Fundamentally Different?

常规机器学习（尤其是 supervised learning）解决的是 **prediction** 问题：给你一张图片 $x$，预测标签 $y$，样本之间默认满足 **i.i.d.（独立同分布）**，而且每个输入对应的“正确答案”通常由人类事先标好。

但一旦问题变成**做决策（decision making）**，这个范式就会在三个地方同时失灵：

第一，**“正确答案”往往连人类自己都标不出来**。Sergey 在课上举了一个机器人抓取（robotic grasping）的例子：给机器人一张桌面摄像头图像，让它输出机械臂的抓取位姿。看起来好像可以让人去标“抓哪里”，但实际上一个抓取动作能不能成功，取决于机械臂指尖接触物体瞬间的摩擦、重心和物理交互结果，而不是图像本身某个静态属性。人类靠眼睛标出来的点，换到真实物理接触里经常抓空或滑落；反过来，如果让机器人自己试、只用“抓没抓起来”这种简单的成败信号（reward）去迭代，最终学出来的策略甚至能超过当初采集数据的平均表现。

第二，**动作会改变未来的输入分布，不再满足 i.i.d.**。今天打了一把方向盘，下一秒摄像头看到的路况就彻底变了——你的每一个输出都会反过来塑造你接下来要面对的世界。

第三，**Credit Assignment（延迟归因）**。就像一门课期末挂科，真正导致挂科的并不是出成绩那一天做的事，而是期中考试没复习好，只是当时你还没收到最终的坏结果。在顺序决策里，好动作和坏动作的后果往往要隔很多步才显现。

所以强化学习（RL）本质上是**基于学习的决策数学框架**：输入是 observations，输出是 actions，中间没有逐帧的“标准答案”，只有环境反馈回来的 consequences（reward）。Sergey 在 2026 课上拿“训练小狗做动作”和同学互动过一个很直观的建模问题（RL 的思想本来就源于心理学）：如果站在**小狗（而不是主人）**的视角，它的状态 $\mathbf{s}$ 不仅包括自己身体的姿态构型，还必须把“主人刚刚发出的口令”也拼进状态里。

## Why Not Just Scale Up Imitation of Human Data?

大模型时代一个绕不开的问题是：既然靠互联网海量人类数据做监督预训练已经能做出非常强的 LLM 和多模态模型，为什么还要学 RL？

Sergey 课上的判断非常直白：**纯粹模仿人类数据，天花板就是人类已有的解法分布。** 它很擅长在海量数据里“索引”并组合出像人类一样的答案，但它天生缺乏**发现超越人类新解法（superhuman solutions）**的机制。AlphaGo 对阵李世石的第 37 手（Move 37）就是最典型的例子——围棋下了几千年，人类棋手几乎不会走那一步，但 RL 通过自我博弈和优化最终胜率，自己“发明”了它。

同样地，这也是为什么如今几乎所有前沿方向最后都要接上 RL：
- **具身智能与复杂物理控制**：四足机器人端到端复杂地形穿越（Rudin et al., 2022）、人形机器人全身动作模仿与物理交互（VideoMimic, 2025），以及通用操作基础模型（如 Physical Intelligence 的 $\pi$ 系列）。
- **大语言模型与生成模型**：用 RLHF / 推理 RL 让模型对齐人类偏好或学会长链条推理；用 DDPO 等方法对扩散生图模型直接优化下游目标（Sergey 顺带举了个极好玩的 **Reward Hacking** 翻车案例：让 DDPO 模型生成“两只海豚”拿高奖励时，它有时干脆在**三只海豚旁边直接画一个大大的数字 `2`** 骗过打分器）。
- **非直觉的工程与金融优化**：Google 用 RL 做 TPU 芯片布局布线（你在 Google Cloud 上用过的 TPU 很可能就是 RL 参与设计的）、交通流调度，以及量化交易（课上有同学问 RL 是否用于算法交易，Sergey 笑答：“肯定在用，但干这行的人绝不会告诉我细节，那是商业机密”）。

## The Bitter Lesson & The Single-Algorithm Hypothesis

课的最后一部分谈了为什么这门课叫 **Deep** Reinforcement Learning，而不是传统的控制论或手写规则 AI。

回看过去十年的计算机视觉就能明白：以前做车辆检测，工程师会手写“前面两个灯、下面四个轮子”的特征规则；现在没人这么干了，因为人工归纳的特征永远敌不过端到端从数据里学出来的表征。Richard Sutton 在著名的 *The Bitter Lesson* 里总结过同一个规律——从长远看，**能随着算力和数据规模持续扩展的通用学习方法，最终总会赢过人类手工塞进去的领域先验**。

（注：Sergey 特意提醒 *The Bitter Lesson* 经常被误读成“什么结构都不要设计，瞎堆算力就行”。真正的核心在于：你设计的机制应该帮算法更好地**从经验和计算中学习**，而不是替算法把具体任务解法写死。）

一个很有意思的神经科学佐证是 **BrainPort（“用舌头看世界”）** 实验：盲人戴上摄像头，把画面转成低分辨率电脉冲阵列放在舌头上，训练一段时间后，大脑竟然能学会用舌头触觉去“看”物体轮廓甚至抓球。类似地，把雪貂的视神经接到听觉皮层，听觉皮层也会发育出视觉处理能力。这强烈暗示：**生物智能很可能不是由几百个孤立的专用模块拼起来的，而是同一套通用学习算法在不同感官输入和动作输出上的实例。**

放在工程上，这个“单一通用算法”需要同时做到两件事：
1. **Deep**：能从高维复杂感官输入（图像、语言、本体感知）中可扩展地学习表征；
2. **RL**：能把这些表征映射到复杂的长程连续决策上，并且不断通过试错自我超越。

就像 Alan Turing 在 1950 年那句很有名的话：与其直接写程序去模拟一个成年人的心智，不如先造一个“儿童心智”，再让它通过学习自己成长起来。这正是后面二十多讲真正要解决的问题。
