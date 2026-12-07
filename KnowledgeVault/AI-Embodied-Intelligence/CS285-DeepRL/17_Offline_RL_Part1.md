---
title: "Lecture 17: Offline Reinforcement Learning (Part 1: Stitching, Distributional Shift & Policy Constraints)"
course: "UC Berkeley CS 185/285: Deep Reinforcement Learning (Spring 2026)"
instructor: "Sergey Levine"
sources:
  - "Official Slides (Spring 2026): https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/slides/lec-17.pdf"
  - "Official Video (Spring 2026): https://www.youtube.com/watch?v=u2Ug046R0xk"
  - "Official Discussion Section 9 (Spring 2026): https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/sections/section-9.pdf"
tags:
  - cs285
  - reinforcement-learning
  - offline-rl
  - distributional-shift
  - stitching
  - policy-constraints
---

# Lecture 17: Offline Reinforcement Learning (Part 1)

Course Hub: [[00_CS285_Course_Overview]] · Prev: [[16_Model_Based_RL_Part2]] · Next: [[18_Offline_RL_Part2]]

为什么机器学习在计算机视觉和自然语言处理上势如破竹，但在机器人和真实决策系统里却步履维艰？Sergey 开场把现代 AI 劈成两半：以大模型/图像生成为代表的 **Data-Driven AI** 擅长吃进海量真实数据，却只会模仿数据、不去主动优化一个超越人类的目标；传统 **Online RL** 能像 AlphaGo 的“第 37 手”那样涌现出人类从未想过的妙手，却离不开廉价、安全的在线试错环境。**Offline RL（离线强化学习 / Batch RL）**试图把两者焊在一起——给你一份由未知行为策略 $\pi_\beta$ 事先采好的静态历史数据集 $\mathcal{D} = \{(\mathbf{s}_i, \mathbf{a}_i, r_i, \mathbf{s}_i')\}_{i=1}^N$，**训练期间绝对禁止与环境做任何新的交互**，要求你直接从中榨出尽可能强的最优策略 $\pi$。

## What Is Offline RL, and How Can It Beat the Dataset?

先把三种范式的边界彻底划清：
- **On-Policy RL**：策略 $\pi_k$ 在环境里采一批数据，更新成 $\pi_{k+1}$，旧数据立刻扔掉；
- **Off-Policy RL**：维护一个 Replay Buffer $\mathcal{D}$，每次迭代把新策略 $\pi_k$ 采的数据不断塞进池子，再混合旧数据更新 $\pi_{k+1}$——**关键在于训练循环里依然有持续的在线环境交互**；
- **Offline RL**：数据只用某个（甚至多个混合的）未知策略 $\pi_\beta$ 采一次，之后彻底断开环境连接；训练全程只对着静态缓冲池 $\mathcal{D}$ 炼丹，直到最终部署上线（或者把它作为安全高效的预训练起点，再做少量 **Online Finetuning**）。

听到这里，很多人第一反应会质疑：*“不能试错，只看固定数据，那岂不就是模仿学习（Behavioral Cloning）？离线 RL 凭什么能比数据里的最好轨迹还强？”*

Offline RL 真正超越数据集靠的是三个层次的能力：
1. **甄别精华（Filtering the good stuff）**：历史数据往往良莠不齐（混杂着高手、新手甚至随机探索的垃圾轨迹），Offline RL 能根据奖励信号自动挑出高回报行为，而盲目模仿只会把好坏平均成平庸；
2. **神经网络泛化（Generalization）**：在相似状态上学到的好决策可以泛化到邻近状态；
3. **轨迹拼接（Stitching）**——这是动态规划（Bellman Backup）赋予 Offline RL 最惊艳的超能力！

![[assets/lec17/slide_08.png]]

- **Macro-scale Stitching（宏观拼接）**：假设数据里有一条轨迹从 $A$ 走到 $B$，另一条完全无关的轨迹从 $B$ 走到 $C$，数据里**从未出现过**一条从 $A$ 直接到 $C$ 的完整轨迹。因为 $Q$-learning 沿着状态转移一步步把 $C$ 的高价值传回 $B$、再从 $B$ 传回 $A$，算法能凭空拼出一条数据里根本不存在的最优通路 $A \to B \to C$！
- **Micro-scale Stitching（微观拼接）**：现实连续控制里更常见的是这种情形——数据里满是歪歪扭扭、东晃西晃的次优轨迹（图中黑色波浪线），每条轨迹都在某些局部路段走得不错、在另一些路段走偏了。Offline RL 能在每一个交叉节点无缝缝合不同轨迹的局部最优段，拼出一条笔直顺滑的高速最优轨迹（蓝色直线），**严格超越数据集里任何一条单条轨迹！**

## The Fundamental Challenge: Counterfactual Queries & Distributional Shift

既然 Off-Policy RL（比如 DQN、SAC）本来就是从 Replay Buffer 里采样更新的，那直接把离线数据集 $\mathcal{D}$ 倒进 SAC 的 Replay Buffer、关掉环境采样开关跑不就行了？

答案是：**能跑，但几乎一定会炸穿地心。**

核心死结在于 **Counterfactual Queries（反事实查询）**。想象一辆自动驾驶汽车，离线训练集里全都是人类老老实实沿着车道线直行的数据；训练途中，策略突发奇想问了一句：“如果我现在猛打方向盘冲出车道，回报会高吗？”
- 在 **Online RL** 里，这不是问题——大不了让智能体试一次，撞墙拿到 $-100$ 分，Q 函数立刻被现实毒打纠正；
- 在 **Offline RL** 里，你根本不能试！模型必须仅凭从未见过这个动作的静态数据，去回答一个**分布外（Out-of-Distribution, OOD）动作**的价值。

把这个问题放进标准监督学习（Empirical Risk Minimization, ERM）的显微镜下，灾难的数学机制瞬间暴露无遗：
假设我们用数据分布 $p(\mathbf{x})$ 拟合函数 $f_\theta(\mathbf{x}) \approx y$：

$$\theta \leftarrow \arg\min_\theta \mathbb{E}_{\mathbf{x} \sim p(\mathbf{x}),\, y \sim p(y \mid \mathbf{x})}\!\left[\big(f_\theta(\mathbf{x}) - y\big)^2\right]$$

哪怕测试误差在原分布 $p(\mathbf{x})$ 上已经极低，只要换一个查询分布 $\bar{p}(\mathbf{x}) \neq p(\mathbf{x})$，误差就毫无保证。**更可怕的是，RL 并不是随便换一个分布 $\bar{p}$ 来评估，而是主动求解 $\mathbf{x}^\star = \arg\max_{\mathbf{x}} f_\theta(\mathbf{x})$！**

一旦你在神经网络输出上取 $\arg\max$，优化器就变成了**对抗攻击生成器（Adversarial Optimizer）**——就像给熊猫照片加上微不可察的对抗噪声就能让分类器以 99% 的置信度喊出“长臂猿”一样，策略优化器会精准无误地顺着梯度找到那些**神经网络犯了最大正向估计错误（overestimation error）的 OOD 动作**！

## Where Distributional Shift Hits Every Off-Policy RL Method

把这把解剖刀切进每一类 Off-Policy RL 算法，你会发现 Distributional Shift 无处不在，且在 Q-Learning 中表现得最为惨烈：

### 1. Q-Learning & Q-Function Actor-Critic (Exploding Overestimation!)

盯紧标准 Actor-Critic / Q-Learning 的 Critic 更新公式（`lec-17.pdf` Slide 14 & `section-9.pdf` Eq. 1）：

$$\phi \leftarrow \arg\min_\phi \mathbb{E}_{(\mathbf{s}, \mathbf{a}) \sim \pi_\beta(\mathbf{s}, \mathbf{a})}\!\left[\left\|Q_\phi^{\pi_\theta}(\mathbf{s}, \mathbf{a}) - y\right\|_2^2\right]$$

$$y_i = r(\mathbf{s}_i, \mathbf{a}_i) + \gamma\,\mathbb{E}_{\mathbf{a}' \sim \pi_\theta(\mathbf{a}' \mid \mathbf{s}_i')}\!\left[Q_\phi^{\pi_\theta}(\mathbf{s}_i', \mathbf{a}')\right] \qquad \Big(\text{或 Q-learning 中的 } \max_{\mathbf{a}'} Q_{\bar{\phi}}(\mathbf{s}_i', \mathbf{a}')\Big)$$

注意等号两边的**致命错位**：
- 左边监督拟合的输入 $(\mathbf{s}, \mathbf{a})$ 只能来自数据集分布 $\pi_\beta$（因为我们手里只有数据里实际走过的 $(\mathbf{s}_i, \mathbf{a}_i)$ 对应的真实下一状态 $\mathbf{s}_i'$）；
- 右边构造 TD Target $y_i$ 时，查询的下一动作 $\mathbf{a}'$ 却来自**新策略 $\pi_\theta(\mathbf{a}' \mid \mathbf{s}_i')$**（或者 $\max_{\mathbf{a}'}$）！
- 更雪上加霜的是，Actor 更新 $\theta \leftarrow \arg\max_\theta \mathbb{E}_{\mathbf{a} \sim \pi_\theta(\cdot \mid \mathbf{s})}[Q_\phi(\mathbf{s}, \mathbf{a})]$ **专门把 $\pi_\theta$ 推向 $Q_\phi$ 虚高最离谱的 OOD 动作**！

于是形成一条无人刹车、自我强化的**正反馈灾难链**：
1. $\pi_\theta$ 钻空子找到一个 OOD 动作 $\mathbf{a}_{\text{OOD}}$，其真实价值很差，但神经网络随口给它估了个虚高值 $+100$；
2. 下一步 Bellman Backup 计算 $y_i$ 时，把这个虚高的 $+100$ 当成“标准答案”传染给了前驱状态 $(\mathbf{s}_i, \mathbf{a}_i)$；
3. 因为没有在线环境交互去真的执行 $\mathbf{a}_{\text{OOD}}$ 并打脸纠偏，虚假高估在 Bellman 迭代里一轮接一轮地指数级放大！

直接把标准 Soft Actor-Critic (SAC) 扔到离线 HalfCheetah 数据集上跑，结果极具喜剧色彩也极具警示意义：

![[assets/lec17/slide_17.png]]

哪怕离线数据集大到一百万条转移（$n = 10^6$），左图显示策略的真实回报全程跌在 $-250$ 到 $-750$ 的负数深坑里，**而右图的 $\log Q$ 却飙到了 $10 \sim 20$**——也就是说 SAC 真心以为自己的预期回报高达 $e^{20} \approx 4.8 \times 10^8$！

### 2. Model-Based RL & Off-Policy Policy Gradients

- **Model-Based RL**：动力学模型 $f$ 在 $(\mathbf{s}, \mathbf{a}) \sim \pi_\beta$ 上拟合误差小，但策略 $\pi_\theta$ 在 $f$ 上取 $\arg\max$ 时同样会钻模型误差的空子（见 [[15_Model_Based_RL_Part1]]），而且离线设定下无法收集新数据来堵漏洞；
- **Off-Policy Policy Gradient（Importance Sampling）**：代理目标里带着重要性采样比 $\frac{\pi_\theta(\mathbf{a}_t^{(i)} \mid \mathbf{s}_t^{(i)})}{\pi_\beta(\mathbf{a}_t^{(i)} \mid \mathbf{s}_t^{(i)})} A^{\pi_\theta}(\mathbf{s}_t^{(i)}, \mathbf{a}_t^{(i)})$。只要 $\pi_\theta$ 稍微偏离 $\pi_\beta$，连乘后的权重比就剧烈偏离 $1.0$、方差直接爆炸。顺带一提，为了压住方差而加上的一句正则 $+\beta \log \pi_\theta(\mathbf{a}_t^{(i)} \mid \mathbf{s}_t^{(i)})$（意即“别往没见过的地方跑”），其实就是最雏形的 **Policy Constraint**。

## Three Core Principles for Offline RL

虽然近几年冒出了成百上千篇 Offline RL 论文，但绝大多数有效方法剥开包装后都落在同一个底座上：**用 Value-Based 方法（Q-Learning / Q-Function Actor-Critic）获取 Stitching 能力，再配合以下三大原则之一堵死 Distributional Shift**：

> *“Maximize return while staying close to the dataset.”* (`section-9.pdf`)

1. **Policy Constraints（策略约束）**：直接把策略 $\pi_\theta$ 拴在行为策略 $\pi_\beta$ 附近（如 $D_{\mathrm{KL}}(\pi_\theta \| \pi_\beta) \le \epsilon$），让 Bellman 备份和策略提取都不敢踩进 OOD 雷区（如 AC+BC、BRAC、AWAC）；
2. **Pessimism / Conservative Value Estimation（悲观价值估计）**：不强行绑死策略，而是改写 Critic 训练目标，主动压低 OOD 动作的 $Q$ 值，让 $Q$ 函数宁可低估绝不高估（如 **CQL**）；
3. **Avoid OOD Actions in Updates（完全回避样本外动作）**：重构整个 Bellman 备份方程，从头到尾只用数据集里真正出现过的 $(\mathbf{s}, \mathbf{a}) \in \mathcal{D}$ 训练价值函数，根本不给 OOD 动作任何出场机会（如 **IQL**）。

## Deep Dive: Policy Constraints — Forward KL, Reverse KL & Support

为什么仅仅加上策略约束 $D(\pi_\theta(\cdot \mid \mathbf{s}), \pi_\beta(\cdot \mid \mathbf{s})) \le \epsilon$ 就能止血？
回顾 Bellman 更新的两边：左端在 $\pi_\beta$ 上拟合，右端在 $\pi_\theta$ 上查询。只要 $\pi_\theta$ 和 $\pi_\beta$ 距离足够近，查询动作 $\mathbf{a}' \sim \pi_\theta$ 就被牢牢框死在 $Q$ 值**可靠（reliable）**的区间内，策略只能在可信区里挑选相对更好的动作，彻底摸不到远处那片虚高失控的 OOD 荒原！

那么，散度度量 $D(\cdot, \cdot)$ 到底该选哪一种？KL 散度是不对称的，**Forward KL** 和 **Reverse KL** 在离线 RL 里的性格截然相反：

![[assets/lec17/slide_24.png]]

### 1. Forward KL: $D_{\mathrm{KL}}(\pi_\beta(\mathbf{a} \mid \mathbf{s}) \,\|\, \pi_\theta(\mathbf{a} \mid \mathbf{s}))$ — Mode Covering

展开定义（其中 $\mathbb{E}_{\pi_\beta}[\log \pi_\beta]$ 与 $\theta$ 无关，是常数）：

$$D_{\mathrm{KL}}\!\left(\pi_\beta(\mathbf{a} \mid \mathbf{s}) \,\|\, \pi_\theta(\mathbf{a} \mid \mathbf{s})\right) = \mathbb{E}_{\mathbf{a} \sim \pi_\beta(\cdot \mid \mathbf{s})}\!\left[\log \frac{\pi_\beta(\mathbf{a} \mid \mathbf{s})}{\pi_\theta(\mathbf{a} \mid \mathbf{s})}\right] = -\mathbb{E}_{\mathbf{a} \sim \pi_\beta(\cdot \mid \mathbf{s})}\!\left[\log \pi_\theta(\mathbf{a} \mid \mathbf{s})\right] + \text{const}$$

- **数学特性（Mode Covering / Zero-Avoiding）**：只要某个动作在数据里有非零概率 $\pi_\beta(\mathbf{a} \mid \mathbf{s}) > 0$，但策略敢给它赋 $\pi_\theta(\mathbf{a} \mid \mathbf{s}) \to 0$，KL 散度瞬间飙到 $+\infty$！因此它强迫单峰高斯 $\pi_\theta$ 拼命拉宽去盖住 $\pi_\beta$ 的**所有峰（modes）**——哪怕两个峰中间是空谷（甚至压根是低回报的 OOD 区域），也往往把均值扯到两个峰正中间！
- **工程红利**：它**完全不需要知道或拟合 $\pi_\beta(\mathbf{a} \mid \mathbf{s})$ 的概率密度**！因为期望直接取在数据分布 $\mathbf{a} \sim \pi_\beta$ 上，手头的数据集样本直接拿来算 $-\log \pi_\theta(\mathbf{a}_i \mid \mathbf{s}_i)$ 就是标准 Behavioral Cloning 损失（这也是为什么 PPO + LLM 后训练以及 AC+BC 极其偏爱 Forward KL）。

### 2. Reverse KL: $D_{\mathrm{KL}}(\pi_\theta(\mathbf{a} \mid \mathbf{s}) \,\|\, \pi_\beta(\mathbf{a} \mid \mathbf{s}))$ — Mode Seeking

反过来展开：

$$D_{\mathrm{KL}}\!\left(\pi_\theta(\mathbf{a} \mid \mathbf{s}) \,\|\, \pi_\beta(\mathbf{a} \mid \mathbf{s})\right) = \mathbb{E}_{\mathbf{a} \sim \pi_\theta(\cdot \mid \mathbf{s})}\!\left[\log \frac{\pi_\theta(\mathbf{a} \mid \mathbf{s})}{\pi_\beta(\mathbf{a} \mid \mathbf{s})}\right] = -\mathbb{E}_{\mathbf{a} \sim \pi_\theta(\cdot \mid \mathbf{s})}\!\left[\log \pi_\beta(\mathbf{a} \mid \mathbf{s})\right] - \mathcal{H}\!\left(\pi_\theta(\cdot \mid \mathbf{s})\right)$$

- **数学特性（Mode Seeking / Zero-Forcing）**：只要 $\pi_\beta(\mathbf{a} \mid \mathbf{s}) = 0$（真正的 OOD 动作），$\pi_\theta(\mathbf{a} \mid \mathbf{s})$ 就必须为 $0$，否则付出 $+\infty$ 代价；但反过来，如果 $\pi_\beta$ 有一个差劲的低回报峰，策略完全可以放心给它赋 $0$ 概率、**只死死盯住高回报的那个好峰**！
- **与 MaxEnt RL 的天然同构**：盯着右端看——最小化 $-\mathbb{E}_{\pi_\theta}[Q] + \lambda D_{\mathrm{KL}}(\pi_\theta \| \pi_\beta)$ 等价于最大化 $\mathbb{E}_{\pi_\theta}[Q(\mathbf{s}, \mathbf{a}) + \lambda \log \pi_\beta(\mathbf{a} \mid \mathbf{s})] + \lambda \mathcal{H}(\pi_\theta)$，恰好就是把 $\lambda \log \pi_\beta$ 加进奖励里跑最大熵强化学习（MaxEnt RL）！
- **痛点**：显式计算它必须**先拟合出行为策略密度 $\hat{\pi}_\beta(\mathbf{a} \mid \mathbf{s})$**，这在高维多模态数据上既困难又易引入二次拟合误差（不过下一讲的 AWR / AWAC 将用拉格朗日对偶施展一个绝妙魔术，绕开显式拟合 $\pi_\beta$！）。

### 3. The "Ideal" Constraint: Support Constraint

再往深追一步：其实连 Reverse KL 都还不算最完美！假如数据里 99% 是平庸动作、只有 1% 是绝世好动作，Reverse KL 依然会因为 $\log(0.01)$ 比 $\log(0.99)$ 小很多而惩罚策略去选那个好动作。理论上最理想的约束应该是**支撑集约束（Support Constraint）**：

$$D_{\mathrm{support}}\!\left(\pi_\theta(\cdot \mid \mathbf{s}),\, \pi_\beta(\cdot \mid \mathbf{s})\right) = \mathbb{E}_{\mathbf{a} \sim \pi_\theta(\cdot \mid \mathbf{s})}\!\left[\,\delta\!\big(\pi_\beta(\mathbf{a} \mid \mathbf{s}) = 0\big)\,\right]$$

只要一个动作在数据分布里有支撑（哪怕出现概率只有 1%，只要见过、$Q$ 值可信），就**完全不收惩罚**；只有真正从未出现过的 OOD 动作才严厉禁止。虽然直接用支撑集约束很难求解，但下一讲 [[18_Offline_RL_Part2]] 的 **IQL（Implicit Q-Learning）** 正是用 Expectile Regression 极其巧妙地逼近了这个“支撑集内取最大值”的理想目标！
