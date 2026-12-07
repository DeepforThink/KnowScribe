---
title: "Lecture 21: Midterm Review (Part 1: Imitation Learning, Policy Gradients & Actor-Critic)"
course: "UC Berkeley CS 185/285: Deep Reinforcement Learning (Spring 2026)"
instructor: "Sergey Levine"
sources:
  - "Official Slides (Spring 2026): https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/slides/lec-21.pdf"
  - "Official Video (Spring 2026): https://www.youtube.com/watch?v=I_GE9_LBAPI"
tags:
  - cs285
  - reinforcement-learning
  - midterm-review
  - imitation-learning
  - policy-gradients
  - ppo
  - actor-critic
  - gae
---

# Lecture 21: Midterm Review (Part 1)

Course Hub: [[00_CS285_Course_Overview]] · Prev: [[20_RL_Theory]] · Next: [[22_Midterm_Review_Part2]]

这一讲对应 Spring 2026 期中总复习的上半场，横向打通了课程前三大支柱：**Imitation Learning（模仿学习）、Policy Gradients（策略梯度与 PPO/TRPO）和 Actor-Critic（含 GAE 与 Off-policy Reparameterization）**。比起重复逐页推导，这份复习笔记更聚焦于**贯穿不同章节的统一数学骨架、跨算法横向对比，以及期中考试最常挖坑的概念陷阱**。

## Part 1: Imitation Learning & The $O(\epsilon H^2)$ Unifying Bound

模仿学习最直接的做法是 **Behavioral Cloning (BC)**：把专家轨迹当作独立同分布样本做最大似然估计（MLE）。但它有两个截然不同的失效来源，考试里千万不要混为一谈：

### 1. Distributional Shift: From $O(\epsilon H^2)$ to $O(\epsilon H)$

即便策略在专家分布 $p_{\text{train}}(\mathbf{s}_t)$ 上每步犯错概率很小（$\mathbb{E}_{\mathbf{s}_t \sim p_{\text{train}}}[\pi_\theta(\mathbf{a}_t \neq \pi^\star(\mathbf{s}_t) \mid \mathbf{s}_t)] \le \epsilon$），一旦上线闭环运行，微小的错误就会把智能体带偏到未见过的状态，分布偏移按总变差距离（Total Variation）随时间线性累积：

$$2 D_{\mathrm{TV}}\!\left(p_{\pi_\theta}(\mathbf{s}_t),\, p_{\text{train}}(\mathbf{s}_t)\right) = \sum_{\mathbf{s}_t} \left|p_{\pi_\theta}(\mathbf{s}_t) - p_{\text{train}}(\mathbf{s}_t)\right| \le 2\epsilon t$$

把 $0$-$1$ 代价 $c(\mathbf{s}_t, \mathbf{a}_t) \in [0, 1]$ 在 $H$ 步上累加，利用三角分解拆成“训练分布内误差 + 分布偏移误差”：

$$\sum_{t=1}^{H} \mathbb{E}_{p_{\pi_\theta}}[c(\mathbf{s}_t, \mathbf{a}_t)] \le \sum_{t=1}^{H} \Big(\underbrace{\mathbb{E}_{p_{\text{train}}}[c(\mathbf{s}_t, \mathbf{a}_t)]}_{\le\,\epsilon} + \underbrace{2 D_{\mathrm{TV}}(p_{\pi_\theta}, p_{\text{train}})}_{\le\, 2\epsilon t} \cdot 1\Big) \le \sum_{t=1}^{H}(\epsilon + 2\epsilon t) = O(\epsilon H^2)$$

如何把二次方打回线性 $O(\epsilon H)$？核心是 **DAgger（Dataset Aggregation，Ross et al., 2011）**：直接运行当前策略 $\pi_\theta$ 去采真实会遇到的状态分布 $p_{\pi_\theta}(\mathbf{s}_t)$，请专家在线给这些状态补标动作，再合并回数据集重训，强制让训练分布与测试分布对齐。

### 2. Fitting Failures Even Without Distributional Shift

就算给了无穷多的专家轨迹、没有任何分布偏移，标准高斯 BC 依然会在两种场景下崩盘：
1. **Non-Markovian behavior（非马尔可夫行为）**：人类决策往往依赖历史信息（或隐含意图），只看当前帧 $\mathbf{o}_t$ 无法还原，需要引入序列历史（RNN / Transformer / 动作分块 Action Chunking），同时小心**因果混淆（causal confusion）**（例如只盯着刹车灯而不看前方障碍物）。
2. **Multimodal behavior（多模态动作分布）**：遇到前方树干时，专家一半向左绕、一半向右绕，单峰高斯 MLE 会把均值拟合到两者的平均——直接一头撞上树干！现代机器人模仿学习的主流解法有两条：
   - **Autoregressive Discretization**：把连续动作各维度离散化成 token，用自回归 Transformer 逐维建模任意复杂联合分布；
   - **Flow Matching / Diffusion Policies**：学一个时变速度场 $v_\theta(\mathbf{o}_t, \mathbf{a}_{t,\tau}, \tau)$，通过常微分方程把标准高斯噪声平滑搬运到多模态专家动作分布，既保留连续动作精度，又能完美表达多峰分布。

另外，把目标状态 $\mathbf{g}$ 拼进策略输入 $\pi_\theta(\mathbf{a}_t \mid \mathbf{s}_t, \mathbf{g})$，就能用任意历史轨迹（把轨迹后半段实际到达的状态当作事后目标 $\mathbf{g}$）做 **Goal-Conditioned Behavioral Cloning (GCBC)**，零奖励函数直接学通用到达策略。

## Part 2: Policy Gradients, Importance Sampling & PPO / TRPO

把 REINFORCE、Off-Policy IS、PPO 和 TRPO 放在同一条逻辑链上看，其实只围绕两个问题打转：**怎么降方差？** 和 **怎么安全地复用旧策略采的样本？**

### 1. REINFORCE & The Unbiased Baseline Check

回顾基本策略梯度 $\nabla_\theta J(\theta) = \mathbb{E}_{\tau \sim p_\theta}\!\left[\sum_{t=1}^H \nabla_\theta \log \pi_\theta(\mathbf{a}_t\mid\mathbf{s}_t)\,\big(\hat{Q}_t - b(\mathbf{s}_t)\big)\right]$。考试极爱考“**哪些基线合法、哪些会引入偏差**”：
- 常数 $b$（如 batch 平均回报）或**仅依赖当前及过去状态的函数** $b(\mathbf{s}_t)$：**严格无偏**，因为对 $\mathbf{a}_t$ 取期望时 $\mathbb{E}_{\mathbf{a}_t \sim \pi_\theta}[\nabla_\theta \log \pi_\theta(\mathbf{a}_t\mid\mathbf{s}_t)] = \nabla_\theta \int \pi_\theta d\mathbf{a}_t = 0$，哪怕 $\hat{V}_\phi(\mathbf{s}_t)$ 拟合得一塌糊涂也不会带来偏差！
- 依赖当前动作的函数 $b(\mathbf{s}_t, \mathbf{a}_t)$（或依赖由 $\mathbf{a}_t$ 引起的未来状态 $\mathbf{s}_{t+1}$）：**有偏！** 因为无法从 $\mathbb{E}_{\mathbf{a}_t}[\cdot]$ 里提出来。

### 2. Importance Sampling, Clipped Surrogate & The Subtle PPO Trap

想用旧策略 $\pi_\theta$ 采的轨迹 $\tau$ 去评估新策略 $\pi_{\theta'}$，精确的重要性采样（Importance Sampling）权重是整条轨迹的概率比：

$$J(\theta') = \mathbb{E}_{\tau \sim p_\theta(\tau)}\!\left[\frac{p_{\theta'}(\tau)}{p_\theta(\tau)} r(\tau)\right], \qquad \frac{p_{\theta'}(\tau)}{p_\theta(\tau)} = \prod_{t=1}^{H} \frac{\pi_{\theta'}(\mathbf{a}_t \mid \mathbf{s}_t)}{\pi_\theta(\mathbf{a}_t \mid \mathbf{s}_t)}$$

环境转移概率 $p(\mathbf{s}_{t+1}\mid \mathbf{s}_t, \mathbf{a}_t)$ 恰好全消掉了，但 $H$ 个比值连乘会导致方差随步长指数爆炸。因此实战采用**一阶局部近似**：直接忽略新旧策略的状态边缘分布差异（用 $p_\theta(\mathbf{s}_t)$ 近似 $p_{\theta'}(\mathbf{s}_t)$），只保留当前单步动作概率比 $\frac{\pi_{\theta'}(\mathbf{a}_t\mid\mathbf{s}_t)}{\pi_\theta(\mathbf{a}_t\mid\mathbf{s}_t)}$。

但只要 $\pi_{\theta'}$ 跑得离 $\pi_\theta$ 太远，这个近似立刻失效、策略会一脚踩空训崩。**PPO** 的核心做法是对重要性权重做截断（clipping），限制单步概率增减幅度在 $[1-\epsilon, 1+\epsilon]$ 内（如 $\epsilon = 0.1$ 或 $0.2$）：

![[assets/lec21/slide_19.png]]

**期中必考细节（`lec-21.pdf` Slide 20 “One more detail”）**：为什么 PPO 不能只写成 $\mathrm{clip}\!\left(\frac{\pi_{\theta'}}{\pi_\theta}, 1-\epsilon, 1+\epsilon\right) A^{\pi_\theta}$，而必须再套一层悲观的 $\min$：

$$L^{\mathrm{CLIP}}(\theta') = \mathbb{E}_t\!\left[\min\!\left(r_t(\theta') A_t,\; \operatorname{clip}\!\big(r_t(\theta'),\, 1-\epsilon,\, 1+\epsilon\big) A_t\right)\right], \qquad r_t(\theta') = \frac{\pi_{\theta'}(\mathbf{a}_t \mid \mathbf{s}_t)}{\pi_\theta(\mathbf{a}_t \mid \mathbf{s}_t)}$$

拆开正负号就秒懂了！假设某个动作很差（$A_t < 0$），我们希望压低它的概率 $r_t < 1$：
- 如果只用 clip 而**不取 $\min$**：当策略抽风把烂动作的概率大幅**提高**到 $r_t > 1+\epsilon$ 时，clip 会把权重锁死在 $1+\epsilon$、梯度直接归零——策略**偏离数据往反方向狂奔居然完全不付代价**！
- 套上 $\min$ 之后：当 $A_t < 0$ 且 $r_t > 1+\epsilon$ 时，未截断项 $r_t A_t < (1+\epsilon)A_t$ 更小，于是 $\min$ 选中未截断项，**强行保留负梯度把策略拉回来**；只有在往正确方向走过头（$A_t > 0$ 时 $r_t > 1+\epsilon$，或 $A_t < 0$ 时 $r_t < 1-\epsilon$）时才真正截断梯度！这就是“只截断过度的乐观收益，绝不掩盖越界的错误惩罚”。

### 3. Unifying Proof Insight: BC Compounding Error $\equiv$ TRPO Trust Region Bound

课程前半段最精彩的一次大一统出现在 Slide 22–28：**为什么上面忽略状态分布差异 $p_{\theta'}(\mathbf{s}_t) \approx p_\theta(\mathbf{s}_t)$ 在小步长下是合理的？**

先由 **Performance Difference Identity（策略迭代恒等式）** 把两个策略的回报差精确写成新策略状态分布下的旧优势期望：

$$J(\theta') - J(\theta) = \sum_{t=1}^{H} \mathbb{E}_{\mathbf{s}_t \sim p_{\theta'}(\mathbf{s}_t)}\!\left[\mathbb{E}_{\mathbf{a}_t \sim \pi_{\theta'}(\cdot\mid\mathbf{s}_t)}\!\left[A^{\pi_\theta}(\mathbf{s}_t, \mathbf{a}_t)\right]\right]$$

接着，如果强制 $\pi_{\theta'}$ 与 $\pi_\theta$ 在每个状态下的总变差距离不超过 $\epsilon$（即 $\frac{1}{2}\sum_{\mathbf{a}_t}|\pi_{\theta'}(\mathbf{a}_t\mid\mathbf{s}_t) - \pi_\theta(\mathbf{a}_t\mid\mathbf{s}_t)| \le \epsilon$），**套用和 Part 1 模仿学习一模一样的归纳证明**，立得状态分布偏移上界 $\frac{1}{2}\sum_{\mathbf{s}_t}|p_{\theta'}(\mathbf{s}_t) - p_\theta(\mathbf{s}_t)| \le \epsilon t$！于是将外层期望从未知的 $p_{\theta'}(\mathbf{s}_t)$ 替换成已知的 $p_\theta(\mathbf{s}_t)$，代价完全可控：

$$J(\theta') - J(\theta) \ge \underbrace{\sum_{t=1}^{H} \mathbb{E}_{\mathbf{s}_t \sim p_\theta(\mathbf{s}_t)}\!\left[\mathbb{E}_{\mathbf{a}_t \sim \pi_\theta}\!\left[\frac{\pi_{\theta'}(\mathbf{a}_t\mid\mathbf{s}_t)}{\pi_\theta(\mathbf{a}_t\mid\mathbf{s}_t)} A^{\pi_\theta}(\mathbf{s}_t, \mathbf{a}_t)\right]\right]}_{\text{tractable surrogate }\bar{A}(\theta')} - \sum_{t=1}^{H} 2\epsilon t\, C$$

其中 $C = \max_{\mathbf{s},\mathbf{a}} |A^{\pi_\theta}(\mathbf{s},\mathbf{a})| = O(H r_{\max})$（无限折扣时为 $O(\frac{r_{\max}}{1-\gamma})$）。再利用 **Pinsker 不等式** $D_{\mathrm{TV}}(p, q) \le \sqrt{\frac{1}{2} D_{\mathrm{KL}}(p \| q)}$，把难算的 TV 约束换成平滑可微的 KL 散度约束 $D_{\mathrm{KL}}(\pi_{\theta'} \| \pi_\theta) \le \delta$，就导出了 **TRPO** 与 **KL-penalized PPO**——最大化右侧代理下界，就能在理论上保证策略单调提升！

## Part 3: Actor-Critic, GAE & Off-Policy Reparameterization

REINFORCE 用单条轨迹蒙特卡洛回报 $\hat{Q}_t$ 估计优势，无偏但方差极大；**Actor-Critic** 引入拟合的价值函数 $\hat{V}_\phi^\pi(\mathbf{s}_t)$ 替换未来随机回报，形成 $n$-step 优势估计的连续谱：

$$\hat{A}_n^\pi(\mathbf{s}_t, \mathbf{a}_t) = \sum_{t'=t}^{t+n-1} \gamma^{t'-t} r(\mathbf{s}_{t'}, \mathbf{a}_{t'}) + \gamma^n \hat{V}_\phi^\pi(\mathbf{s}_{t+n}) - \hat{V}_\phi^\pi(\mathbf{s}_t)$$

- $n = 1$（1-step TD）：方差极低，但只要 Critic $\hat{V}_\phi$ 不准（实战中它永远不准！）就会引入明显偏差；
- $n = \infty$（Monte Carlo with baseline）：零偏差，但方差随步长剧增。

### Generalized Advantage Estimation (GAE)

Schulman 等人提出的 **GAE** 的思路极其漂亮：**干嘛非得只选一个截断点 $n$？把所有 $n = 1, 2, \dots, \infty$ 的截断估计按指数衰减权重 $w_n \propto \lambda^{n-1}$ 全部加权平均！** 展开代数化简后，它竟然优雅地坍缩成了 1-step TD 误差 $\delta_{t'} = r(\mathbf{s}_{t'}, \mathbf{a}_{t'}) + \gamma \hat{V}_\phi^\pi(\mathbf{s}_{t'+1}) - \hat{V}_\phi^\pi(\mathbf{s}_{t'})$ 的指数加权和：

$$\hat{A}_{\mathrm{GAE}}^\pi(\mathbf{s}_t, \mathbf{a}_t) = \sum_{t'=t}^{\infty} (\gamma \lambda)^{t'-t} \delta_{t'}$$

![[assets/lec21/slide_32.png]]

（注：$\lambda \in [0, 1]$ 与折扣因子 $\gamma$ 起着类似的方差抑制作用，但**不改变原 MDP 的优化目标**——$\lambda = 0$ 严格退化为 1-step TD 优势 $\delta_t$，$\lambda = 1$ 严格退化为无偏的蒙特卡洛折扣回报减基线 $\sum_{t'\ge t}\gamma^{t'-t}r_{t'} - \hat{V}_\phi^\pi(\mathbf{s}_t)$。实战中 PPO 几乎标配 GAE-$\lambda \approx 0.95$ 加上 batch 内 Advantage Centering / Normalization。）

### Off-Policy Actor-Critic with Reparameterization

如果不想像 A3C / PPO 那样每次更新完都把旧数据扔掉，可以转而学习状态-动作价值函数 $\hat{Q}_\phi^\pi(\mathbf{s}, \mathbf{a})$ 并引入 **Replay Buffer**：
- Critic 用任意历史转换 $(\mathbf{s}_i, \mathbf{a}_i, \mathbf{s}_i', r_i)$ 做 TD 更新，目标里的新动作由**当前策略**采出：$y_i = r_i + \gamma \mathbb{E}_{\mathbf{a}' \sim \pi_\theta(\cdot\mid\mathbf{s}_i')}[\hat{Q}_\phi^\pi(\mathbf{s}_i', \mathbf{a}')]$；
- Actor 在连续动作空间里直接利用**重参数化技巧（Reparameterization Trick）**把 $\mathbf{a} = f_\theta(\mathbf{s}, \boldsymbol{\xi})$（$\boldsymbol{\xi} \sim \mathcal{N}(0, I)$）代入 Critic，直接沿 $\nabla_\theta \hat{Q}_\phi^\pi(\mathbf{s}, f_\theta(\mathbf{s}, \boldsymbol{\xi}))$ 反传确定性路径导数（pathwise gradient），方差比 score-function 梯度小几个数量级！

## Diagnostic Checklist & Exam Traps (Part 1)

| Concept / Question | Common Exam Trap | Crisp Ground Truth |
| :--- | :--- | :--- |
| **BC vs. DAgger Scaling** | 认为只要模型容量够大，BC 就能消除 $O(\epsilon H^2)$ 误差 | 容量大只能压低单步 $\epsilon$，无法消除 $H^2$ 依赖；必须像 DAgger 那样在 $p_{\pi_\theta}$ 上采状态标注才能降为 $O(\epsilon H)$ |
| **Policy Gradient in POMDPs** | 认为 PG 和 Value-based 一样要求马尔可夫状态 $\mathbf{s}_t$ | 纯 Monte Carlo PG 从未用到马尔可夫性，天然适用于 POMDP；但引入 $\hat{V}(\mathbf{o}_t)$ 自举的 Actor-Critic 会受部分可观测影响 |
| **Baseline Legality** | 用 $\hat{Q}_\phi(\mathbf{s}_t, \mathbf{a}_t)$ 直接当 baseline 减去觉得“更准” | **绝对非法！** 依赖动作 $\mathbf{a}_t$ 的基线破坏 $\mathbb{E}[\nabla \log \pi \cdot b] = 0$，引入严重偏差 |
| **Why PPO Needs `min`** | 认为只把权重 clip 到 $[1-\epsilon, 1+\epsilon]$ 就够安全了 | 少了 $\min$ 后，当 $A < 0$ 且策略把差动作概率往大了推超过 $1+\epsilon$ 时，梯度归零失去拉回惩罚 |
| **GAE $\lambda$ vs. Discount $\gamma$** | 以为调小 $\lambda$ 和调小 $\gamma$ 完全等价 | 调小 $\gamma$ 改变了真实 MDP 的最优策略定义（变短视）；调小 $\lambda$ 仅在估计同一目标的 Bias-Variance 间权衡 |

下半场 [[22_Midterm_Review_Part2]] 继续串联 Q-Learning、变分推断、Control as Inference / IRL、Model-Based RL 与 Offline RL 的核心推导与诊断题。
