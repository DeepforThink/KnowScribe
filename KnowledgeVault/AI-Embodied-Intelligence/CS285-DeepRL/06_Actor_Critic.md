---
title: "Lecture 6: Actor-Critic (Policy Evaluation, TD Bootstrapping, GAE & Off-Policy Extensions)"
course: "UC Berkeley CS 185/285: Deep Reinforcement Learning (Spring 2026)"
instructor: "Sergey Levine"
sources:
  - "Official Slides (Spring 2026): https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/slides/lec-6.pdf"
  - "Official Video (Spring 2026): https://www.youtube.com/watch?v=MzIWiNzrCvw"
  - "Official Discussion Section 3 (Spring 2026): https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/sections/section-3.pdf"
tags:
  - cs285
  - reinforcement-learning
  - actor-critic
  - temporal-difference
  - gae
---

# Lecture 6: Actor-Critic

Course Hub: [[00_CS285_Course_Overview]] · Prev: [[05_Policy_Gradients]] · Next: [[07_Value_Based_RL]]

上一讲我们通过 Causality（Reward-to-Go）和 Baseline 把 REINFORCE 的方差拉低了一大截，但核心瓶颈依然没变：公式里的 $\hat{Q}_t^{(i)} = \sum_{t'=t}^{H} r(\mathbf{s}_{t'}^{(i)}, \mathbf{a}_{t'}^{(i)})$ 只是从 $(\mathbf{s}_t^{(i)}, \mathbf{a}_t^{(i)})$ 出发跑出**单条轨迹**的蒙特卡洛采样估计。只要环境或策略稍有随机性，同一步动作对应的未来回报就可能天差地别。这一讲我们引入专门拟合价值函数的 **Critic** 来替代高方差的单样本回报，建立完整的 **Actor-Critic** 框架、讲透 Bias-Variance Tradeoff 与 **GAE-$\lambda$**，并把路直接铺到 Off-Policy Actor-Critic。

## Improving Policy Gradients with Value Functions

回顾带折扣 Reward-to-Go 与状态价值基线的策略梯度公式（官方 `section-3.pdf` 默认记号，时间步从 $0$ 到 $H-1$）：

$$\nabla_\theta J(\theta) = \mathbb{E}_{\tau \sim p_\theta(\tau)}\!\left[\sum_{t=0}^{H-1} \nabla_\theta \log \pi_\theta(\mathbf{a}_t \mid \mathbf{s}_t)\left(\sum_{t'=t}^{H-1} \gamma^{t'-t} r(\mathbf{s}_{t'}, \mathbf{a}_{t'}) - \hat{V}_\phi^\pi(\mathbf{s}_t)\right)\right]$$

利用期望的嵌套展开（Tower Property），先对前缀 $\tau_{0:t} = (\mathbf{s}_0, \mathbf{a}_0, \dots, \mathbf{s}_t, \mathbf{a}_t)$ 取外层期望，再对未来轨迹 $\tau_{t+1:H-1}$ 取条件期望，单样本 Reward-to-Go 在条件期望下恰好就是真实的动作价值函数 $Q^\pi(\mathbf{s}_t, \mathbf{a}_t)$：

$$\mathbb{E}_{\tau_{t+1:H-1} \mid \mathbf{s}_t, \mathbf{a}_t}\!\left[\sum_{t'=t}^{H-1} \gamma^{t'-t} r(\mathbf{s}_{t'}, \mathbf{a}_{t'})\right] = Q^\pi(\mathbf{s}_t, \mathbf{a}_t) = r(\mathbf{s}_t, \mathbf{a}_t) + \gamma\,\mathbb{E}_{\mathbf{s}_{t+1} \sim p(\cdot \mid \mathbf{s}_t, \mathbf{a}_t)}\!\left[V^\pi(\mathbf{s}_{t+1})\right]$$

将状态价值 $V^\pi(\mathbf{s}_t)$ 作为基线减去，就得到衡量动作 $\mathbf{a}_t$ 比当前策略平均水平好多少的**优势函数（Advantage Function）**：

$$A^\pi(\mathbf{s}_t, \mathbf{a}_t) = Q^\pi(\mathbf{s}_t, \mathbf{a}_t) - V^\pi(\mathbf{s}_t)$$

因此，策略梯度可以等价地写成两种无偏形式：

$$\begin{aligned}
\nabla_\theta J(\theta) &= \mathbb{E}_{\tau \sim p_\theta(\tau)}\!\left[\sum_{t=0}^{H-1} \nabla_\theta \log \pi_\theta(\mathbf{a}_t \mid \mathbf{s}_t)\, A^\pi(\mathbf{s}_t, \mathbf{a}_t)\right] \\
&= \mathbb{E}_{\tau \sim p_\theta(\tau)}\!\left[\sum_{t=0}^{H-1} \nabla_\theta \log \pi_\theta(\mathbf{a}_t \mid \mathbf{s}_t)\Big(r(\mathbf{s}_t, \mathbf{a}_t) + \gamma V^\pi(\mathbf{s}_{t+1}) - V^\pi(\mathbf{s}_t)\Big)\right]
\end{aligned}$$

上面第二步只需要拟合**一个**状态价值网络 $\hat{V}_\phi^\pi(\mathbf{s})$（输入维度比 $Q(\mathbf{s}, \mathbf{a})$ 更低、更容易拟合），就能同时估计 $Q^\pi(\mathbf{s}_t, \mathbf{a}_t) \approx r(\mathbf{s}_t, \mathbf{a}_t) + \gamma \hat{V}_\phi^\pi(\mathbf{s}_{t+1})$ 和基线 $V^\pi(\mathbf{s}_t) \approx \hat{V}_\phi^\pi(\mathbf{s}_t)$。把真实的 $V^\pi$ 替换成神经网络估计 $\hat{V}_\phi^\pi$，就得到经典的 1-step Actor-Critic 梯度估计量：

$$\nabla_\theta J(\theta) \approx \frac{1}{N}\sum_{i=1}^{N}\sum_{t=0}^{H-1} \nabla_\theta \log \pi_\theta(\mathbf{a}_t^{(i)} \mid \mathbf{s}_t^{(i)})\underbrace{\Big(r(\mathbf{s}_t^{(i)}, \mathbf{a}_t^{(i)}) + \gamma \hat{V}_\phi^\pi(\mathbf{s}_{t+1}^{(i)}) - \hat{V}_\phi^\pi(\mathbf{s}_t^{(i)})\Big)}_{\hat{A}_{\mathrm{C}}^\pi(\mathbf{s}_t^{(i)}, \mathbf{a}_t^{(i)}) \,=\, \delta_t^{(i)}}$$

（注：这里 $\delta_t = r(\mathbf{s}_t, \mathbf{a}_t) + \gamma \hat{V}_\phi^\pi(\mathbf{s}_{t+1}) - \hat{V}_\phi^\pi(\mathbf{s}_t)$ 称为 **TD Residual / TD Error**。由于 $\hat{V}_\phi^\pi(\mathbf{s}_{t+1})$ 已经对从 $\mathbf{s}_{t+1}$ 出发的所有未来轨迹做了平均，方差比单样本蒙特卡洛大幅下降，但只要 $\hat{V}_\phi^\pi \neq V^\pi$，梯度就不再无偏。）

### Bias-Variance Exercise: Where Does the Hat Break Unbiasedness?

官方 `section-3.pdf` 给了一道极其经典的辨析题——下面四个版本唯一的区别是哪些 $V$ 头上戴了近似帽（$\hat{V}_\phi^\pi$ vs. 真实 $V^\pi$），哪几个是**严格无偏**的，哪几个是**有偏**的？

1. $\mathbb{E}_\tau\big[\sum_t \nabla_\theta \log \pi_\theta(\mathbf{a}_t \mid \mathbf{s}_t)\,(r_t + \gamma V^\pi(\mathbf{s}_{t+1}) - V^\pi(\mathbf{s}_t))\big]$ —— **无偏**
2. $\mathbb{E}_\tau\big[\sum_t \nabla_\theta \log \pi_\theta(\mathbf{a}_t \mid \mathbf{s}_t)\,(r_t + \gamma V^\pi(\mathbf{s}_{t+1}) - \hat{V}_\phi^\pi(\mathbf{s}_t))\big]$ —— **无偏**
3. $\mathbb{E}_\tau\big[\sum_t \nabla_\theta \log \pi_\theta(\mathbf{a}_t \mid \mathbf{s}_t)\,(r_t + \gamma \hat{V}_\phi^\pi(\mathbf{s}_{t+1}) - V^\pi(\mathbf{s}_t))\big]$ —— **有偏**
4. $\mathbb{E}_\tau\big[\sum_t \nabla_\theta \log \pi_\theta(\mathbf{a}_t \mid \mathbf{s}_t)\,(r_t + \gamma \hat{V}_\phi^\pi(\mathbf{s}_{t+1}) - \hat{V}_\phi^\pi(\mathbf{s}_t))\big]$ —— **有偏**

为什么 (2) 无偏而 (3)、(4) 有偏？核心只看近似误差依赖不依赖当前动作 $\mathbf{a}_t$：
- 对于减掉的当前状态基线 $\hat{V}_\phi^\pi(\mathbf{s}_t)$，它只依赖 $\mathbf{s}_t$，与 $\mathbf{a}_t$ 无关，因此可以提到内层动作期望之外：
  $$\mathbb{E}_{\mathbf{s}_t}\!\left[\hat{V}_\phi^\pi(\mathbf{s}_t)\,\underbrace{\mathbb{E}_{\mathbf{a}_t \sim \pi_\theta(\cdot \mid \mathbf{s}_t)}[\nabla_\theta \log \pi_\theta(\mathbf{a}_t \mid \mathbf{s}_t)]}_{=\,0}\right] = 0$$
  所以哪怕 $\hat{V}_\phi^\pi(\mathbf{s}_t)$ 错得离谱，也绝不引入偏差；
- 但对于下一状态的自举项 $\gamma \hat{V}_\phi^\pi(\mathbf{s}_{t+1})$，下一状态 $\mathbf{s}_{t+1} \sim p(\cdot \mid \mathbf{s}_t, \mathbf{a}_t)$ **显式依赖于动作 $\mathbf{a}_t$**！记误差 $e(\mathbf{s}) = \hat{V}_\phi^\pi(\mathbf{s}) - V^\pi(\mathbf{s})$，多出来的偏差项为：
  $$\gamma\,\mathbb{E}_{\mathbf{s}_t, \mathbf{a}_t}\!\left[\nabla_\theta \log \pi_\theta(\mathbf{a}_t \mid \mathbf{s}_t)\,\mathbb{E}_{\mathbf{s}_{t+1} \mid \mathbf{s}_t, \mathbf{a}_t}\big[e(\mathbf{s}_{t+1})\big]\right] \neq 0$$
  只要 Critic 对不同动作导向的后继状态存在系统性高估或低估，偏差就不会抵消。

## Policy Evaluation: Monte Carlo vs. TD Bootstrapping

Actor-Critic 的绿色框任务称为**策略评估（Policy Evaluation）**：给定当前策略 $\pi_\theta$，拟合 $\hat{V}_\phi^\pi(\mathbf{s}) \approx V^\pi(\mathbf{s})$。本质上这就是一个监督回归问题，区别只在于回归目标 $y_t^{(i)}$ 怎么构造。

### 1. Monte Carlo Evaluation

直接用每条轨迹的实测 Reward-to-Go 当标签，构造训练集 $\mathcal{D} = \{(\mathbf{s}_t^{(i)}, y_t^{(i)})\}$，其中 $y_t^{(i)} = \sum_{t'=t}^{H-1} \gamma^{t'-t} r(\mathbf{s}_{t'}^{(i)}, \mathbf{a}_{t'}^{(i)})$，最小化均方误差：

$$\mathcal{L}_{\mathrm{MC}}(\phi) = \frac{1}{2}\sum_{i=1}^{N}\sum_{t=0}^{H-1} \left\|\hat{V}_\phi^\pi(\mathbf{s}_t^{(i)}) - y_t^{(i)}\right\|^2$$

因为函数逼近器（神经网络）本身具有平滑泛化能力，哪怕每个状态只采样到一条轨迹，邻近状态的样本也会被同一个网络一起拟合、自动起到平均降噪的作用。但 MC 目标依然方差偏高，且必须等整条回合跑完才能算出标签。

### 2. Bootstrapped / Temporal Difference (TD) Evaluation & Stop-Gradient Subtlety

理想的无偏回归目标是 $y_t^{(i)} = \mathbb{E}[r(\mathbf{s}_t^{(i)}, \mathbf{a}_t^{(i)}) + \gamma V^\pi(\mathbf{s}_{t+1}^{(i)})]$。我们没有真实的 $V^\pi$，就直接用当前拟合出的 $\hat{V}_\phi^\pi$ 顶上，构成**自举（Bootstrapping）**目标：

$$y_t^{(i)} = r(\mathbf{s}_t^{(i)}, \mathbf{a}_t^{(i)}) + \gamma \hat{V}_\phi^\pi(\mathbf{s}_{t+1}^{(i)})$$

$$\mathcal{L}_{\mathrm{TD}}(\phi) = \frac{1}{2}\sum_{i=1}^{N}\sum_{t=0}^{H-1} \left(\hat{V}_\phi^\pi(\mathbf{s}_t^{(i)}) - \operatorname{sg}\!\Big[r(\mathbf{s}_t^{(i)}, \mathbf{a}_t^{(i)}) + \gamma \hat{V}_\phi^\pi(\mathbf{s}_{t+1}^{(i)})\Big]\right)^2$$

这里极其容易踩坑的一个细节是 **`stop-gradient` 算子 $\operatorname{sg}[\cdot]$**（在 PyTorch 里必须对 `y_t` 调用 `.detach()`）：求 $\nabla_\phi \mathcal{L}_{\mathrm{TD}}(\phi)$ 时**绝不能把梯度反传进目标里的 $\hat{V}_\phi^\pi(\mathbf{s}_{t+1})$**！

为什么不加 stop-gradient 会在随机环境里出错？（即经典的 **Double-Sampling / Residual Gradient Bias**）：
如果不加 stop-gradient，我们实际上是在最小化均方 TD 误差 $\mathbb{E}_{\mathbf{s}' \mid \mathbf{s}, \mathbf{a}}\big[(V_\phi(\mathbf{s}) - r - \gamma V_\phi(\mathbf{s}'))^2\big]$。把其中的随机性拆开（利用 $\mathbb{E}[X^2] = (\mathbb{E}[X])^2 + \mathrm{Var}(X)$）：

$$\mathbb{E}_{\mathbf{s}'}\!\left[\big(V_\phi(\mathbf{s}) - r - \gamma V_\phi(\mathbf{s}')\big)^2\right] = \underbrace{\Big(V_\phi(\mathbf{s}) - r - \gamma \mathbb{E}_{\mathbf{s}'}[V_\phi(\mathbf{s}')]\Big)^2}_{\text{true Bellman error (we want } = 0\text{)}} + \underbrace{\gamma^2\,\mathrm{Var}_{\mathbf{s}'}\!\big(V_\phi(\mathbf{s}')\big)}_{\text{spurious variance penalty!}}$$

即使 $V_\phi$ 已经等于真实价值 $V^\pi$（第一项为 $0$），如果把梯度传过 $V_\phi(\mathbf{s}')$，优化器还是会拼命把所有后继状态的价值都压平以缩小第二项方差，从而**把原本精确的 $V^\pi$ 拉偏**！加上 $\operatorname{sg}[\cdot]$ 之后，单步半梯度（semi-gradient）的期望正好指向真实 Bellman 期望算子的不动点：

$$\mathbb{E}_{\mathbf{s}'}\!\left[\big(V_\phi(\mathbf{s}) - r - \gamma V_\phi(\mathbf{s}')\big)\nabla_\phi V_\phi(\mathbf{s})\right] = \Big(V_\phi(\mathbf{s}) - r - \gamma \mathbb{E}_{\mathbf{s}'}[V_\phi(\mathbf{s}')]\Big)\nabla_\phi V_\phi(\mathbf{s})$$

只要 $V_\phi = V^\pi$，期望半梯度严格为零。

### 3. Discount Factors & Time-Invariant Transitions

在无限步长或循环任务（如持续奔跑的机器人）中，不打折的价值函数 $V^\pi(\mathbf{s})$ 会发散到无穷大。引入折扣因子 $\gamma \in [0, 1)$（实战中常取 $0.99$）不仅让总回报收敛、压低遥远未来的高方差，在数学上还等价于把原 MDP 改造成一个**每走一步都有 $1-\gamma$ 概率直接进入零奖励死亡吸收态（absorbing death state）**的新 MDP：

$$\tilde{p}(\mathbf{s}' \mid \mathbf{s}, \mathbf{a}) = \gamma\, p(\mathbf{s}' \mid \mathbf{s}, \mathbf{a}), \qquad \tilde{p}(\text{death} \mid \mathbf{s}, \mathbf{a}) = 1 - \gamma$$

![[assets/lec06/slide_12.png]]

此外，在无限步长平稳设定下，转移概率 $p(\mathbf{s}_{t+1} \mid \mathbf{s}_t, \mathbf{a}_t)$ 和折扣价值函数都不显式依赖绝对时间步 $t$，因此可以把整条轨迹拆成一条条独立的**状态转移元组（transition）** $(\mathbf{s}_i, \mathbf{a}_i, r_i, \mathbf{s}_i')$ 来写回归损失 $\mathcal{L}(\phi) = \frac{1}{2}\sum_i \|\hat{V}_\phi^\pi(\mathbf{s}_i) - (r_i + \gamma \hat{V}_\phi^\pi(\mathbf{s}_i'))\|^2$（这只是记号上的化简，并没有改变任何数学实质，但为后面的 Replay Buffer 铺平了道路）。

## Batch vs. Online Actor-Critic & Architecture Design

将策略评估与策略梯度拼在一起，就得到完整的 **Batch Actor-Critic** 循环：
1. 用当前策略 $\pi_\theta(\mathbf{a}\mid\mathbf{s})$ 采样一批轨迹/转移 $\{(\mathbf{s}_i, \mathbf{a}_i, r_i, \mathbf{s}_i')\}$；
2. 计算 TD 目标 $y_i = r(\mathbf{s}_i, \mathbf{a}_i) + \gamma \hat{V}_\phi^\pi(\mathbf{s}_i')$，拟合 $\hat{V}_\phi^\pi(\mathbf{s})$（多步回归或若干 SGD 步）；
3. 用拟合好的 Critic 算优势 $\hat{A}^\pi(\mathbf{s}_i, \mathbf{a}_i) = r(\mathbf{s}_i, \mathbf{a}_i) + \gamma \hat{V}_\phi^\pi(\mathbf{s}_i') - \hat{V}_\phi^\pi(\mathbf{s}_i)$；
4. 计算策略梯度 $\nabla_\theta J(\theta) \approx \sum_i \nabla_\theta \log \pi_\theta(\mathbf{a}_i \mid \mathbf{s}_i)\hat{A}^\pi(\mathbf{s}_i, \mathbf{a}_i)$ 并更新 $\theta \leftarrow \theta + \alpha \nabla_\theta J(\theta)$。

（注：实战中还有 **Online Actor-Critic**，即每走**单步** $(\mathbf{s}_i, \mathbf{a}_i, \mathbf{s}_i')$ 就立刻对 $\phi$ 和 $\theta$ 各做一次单样本梯度更新。但单个转移既高度时间相关、又噪声极大，神经网络拿 batch size $=1$ 训几乎必崩！所以在线算法要靠**并行环境采样**救场——同步收集多路 worker 的当前步拼成 batch 就是 **A2C**，异步各自算梯度推向参数服务器就是经典的 **A3C**。）

在网络结构设计上，Actor $\pi_\theta(\mathbf{a}\mid\mathbf{s})$ 和 Critic $\hat{V}_\phi^\pi(\mathbf{s})$ 有两种常见搭法：
- **Separate Networks（独立网络）**：Actor 和 Critic 完全不共享参数。优点是两者梯度尺度、学习率完全解耦，不会互相干扰，在低维状态控制（如 MuJoCo 机器人）和 PPO 实战中通常是最稳定、最省心的默认选择；
- **Shared Trunk / Two-Headed Network（共享主干双头网络）**：当输入是高维图像（Atari 像素）或大模型隐藏层时，共享前面的 CNN / Transformer 特征提取器可以大幅节省算力并让 Critic 的密集回报信号帮 Actor 学好表征，但代价是必须小心调参平衡 Actor Loss、Value Loss 和 Entropy Loss 的系数，否则 Critic 的大梯度会把共享特征拉坏。

## n-Step Returns & Generalized Advantage Estimation (GAE)

现在把两端的优势估计放在一起对比：
- **1-Step TD Critic**：$\hat{A}_{\mathrm{C}}^\pi(\mathbf{s}_t, \mathbf{a}_t) = r_t + \gamma \hat{V}_\phi^\pi(\mathbf{s}_{t+1}) - \hat{V}_\phi^\pi(\mathbf{s}_t)$ —— 方差低，但只要 $\hat{V}_\phi^\pi$ 不准就有明显偏差；
- **Monte Carlo + Baseline**：$\hat{A}_{\mathrm{MC}}^\pi(\mathbf{s}_t, \mathbf{a}_t) = \sum_{t'=t}^{H-1} \gamma^{t'-t} r_{t'} - \hat{V}_\phi^\pi(\mathbf{s}_t)$ —— 严格无偏，但单样本回报方差极高。

如何平滑地控制这个 Bias-Variance Tradeoff？第一步是 **n-Step Return**：先实打实累加 $n$ 步真实奖励，在方差还没彻底炸开之前“截断”，剩下的远期未来交给 Critic 自举兜底：

$$\hat{R}_{n,t}^\pi = \sum_{t'=t}^{t+n-1} \gamma^{t'-t} r(\mathbf{s}_{t'}, \mathbf{a}_{t'}) + \gamma^n \hat{V}_\phi^\pi(\mathbf{s}_{t+n})$$

$$\hat{A}_n^\pi(\mathbf{s}_t, \mathbf{a}_t) = \hat{R}_{n,t}^\pi - \hat{V}_\phi^\pi(\mathbf{s}_t) = \sum_{t'=t}^{t+n-1} \gamma^{t'-t} r(\mathbf{s}_{t'}, \mathbf{a}_{t'}) + \gamma^n \hat{V}_\phi^\pi(\mathbf{s}_{t+n}) - \hat{V}_\phi^\pi(\mathbf{s}_t)$$

当 $n=1$ 时精确退化为 1-step TD 优势 $\hat{A}_{\mathrm{C}}^\pi = \delta_t$；当 $n = H-t$（约定终止态 $\hat{V}_\phi^\pi(\mathbf{s}_H)=0$）时精确退化为无偏的 MC 优势 $\hat{A}_{\mathrm{MC}}^\pi$。因为有 $\gamma^n$ 压着，$\hat{V}_\phi^\pi(\mathbf{s}_{t+n})$ 的拟合偏差会被指数衰减。

![[assets/lec06/slide_23.png]]

但我们何必只赌一个固定的 $n$ 呢？**Generalized Advantage Estimation (GAE)**（Schulman et al., 2016）的妙招是：**干脆在所有 $n=1, 2, \dots$ 处同时截断**，按指数衰减权重 $w_n \propto \lambda^{n-1}$（$\lambda \in [0, 1]$）做加权平均——更偏重截断得早、方差更小的项！

下面完整推导 GAE 如何从无穷加权和化简成极度优雅的 TD 残差折扣和（零跳步）：

**第一步：把 $\hat{A}_n^\pi(\mathbf{s}_t, \mathbf{a}_t)$ 写成 TD 残差 $\delta_{t+l} = r_{t+l} + \gamma \hat{V}_\phi^\pi(\mathbf{s}_{t+l+1}) - \hat{V}_\phi^\pi(\mathbf{s}_{t+l})$ 的裂项和。**
展开 $\sum_{l=0}^{n-1} \gamma^l \delta_{t+l}$：

$$\begin{aligned}
\sum_{l=0}^{n-1} \gamma^l \delta_{t+l}
&= \sum_{l=0}^{n-1} \gamma^l \Big(r_{t+l} + \gamma \hat{V}_\phi^\pi(\mathbf{s}_{t+l+1}) - \hat{V}_\phi^\pi(\mathbf{s}_{t+l})\Big) \\
&= \sum_{l=0}^{n-1} \gamma^l r_{t+l} + \sum_{l=0}^{n-1} \gamma^{l+1}\hat{V}_\phi^\pi(\mathbf{s}_{t+l+1}) - \sum_{l=0}^{n-1} \gamma^l \hat{V}_\phi^\pi(\mathbf{s}_{t+l}) \\
&= \sum_{l=0}^{n-1} \gamma^l r_{t+l} + \gamma^n \hat{V}_\phi^\pi(\mathbf{s}_{t+n}) - \hat{V}_\phi^\pi(\mathbf{s}_t) = \hat{A}_n^\pi(\mathbf{s}_t, \mathbf{a}_t)
\end{aligned}$$

中间的 $\gamma^1 \hat{V}(\mathbf{s}_{t+1}), \dots, \gamma^{n-1}\hat{V}(\mathbf{s}_{t+n-1})$ 全部正负相消！

**第二步：代入无限步长归一化权重 $(1-\lambda)\lambda^{n-1}$，交换求和次序。**

$$\begin{aligned}
\hat{A}_{\mathrm{GAE}}^\pi(\mathbf{s}_t, \mathbf{a}_t)
&= (1-\lambda)\sum_{n=1}^{\infty} \lambda^{n-1} \hat{A}_n^\pi(\mathbf{s}_t, \mathbf{a}_t) \\
&= (1-\lambda)\sum_{n=1}^{\infty} \lambda^{n-1} \sum_{l=0}^{n-1} \gamma^l \delta_{t+l} \\
&= \sum_{l=0}^{\infty} \gamma^l \delta_{t+l} \underbrace{\left((1-\lambda)\sum_{n=l+1}^{\infty} \lambda^{n-1}\right)}_{=\,(1-\lambda)\cdot \frac{\lambda^l}{1-\lambda} \,=\, \lambda^l} \\
&= \sum_{l=0}^{\infty} (\gamma\lambda)^l \delta_{t+l} = \sum_{t'=t}^{\infty} (\gamma\lambda)^{t'-t} \delta_{t'}
\end{aligned}$$

结果惊人地简洁：**GAE-$\lambda$ 就是把一步步的 TD 残差 $\delta_{t'}$ 按有效折扣率 $(\gamma\lambda)$ 向后累加！**
- 当 $\lambda = 0$ 时，$\hat{A}_{\mathrm{GAE}}^\pi(\mathbf{s}_t, \mathbf{a}_t) = \delta_t = r_t + \gamma \hat{V}_\phi^\pi(\mathbf{s}_{t+1}) - \hat{V}_\phi^\pi(\mathbf{s}_t)$（1-step TD，低方差、有偏）；
- 当 $\lambda = 1$ 时，$\hat{A}_{\mathrm{GAE}}^\pi(\mathbf{s}_t, \mathbf{a}_t) = \sum_{l=0}^{\infty} \gamma^l \delta_{t+l} = \sum_{l=0}^{\infty} \gamma^l r_{t+l} - \hat{V}_\phi^\pi(\mathbf{s}_t)$（严格无偏 MC + Baseline，高方差）；
- 实战中 $\lambda \in [0.9, 0.99]$（如 $0.95$）在绝大多数连续控制和 LLM RL 任务上都是绝佳甜点。

**第三步：有限步长 $H$ 的 $O(H)$ 反向递推（Backward Recursion）。**
在有限轨迹上截断至 $H-1$，令 $\hat{A}_{\mathrm{GAE}, H}^\pi = 0$，只需从 $t = H-1$ 倒序扫一遍即可 $O(H)$ 算出所有时间步的 GAE：

$$\hat{A}_{\mathrm{GAE}}^\pi(\mathbf{s}_t, \mathbf{a}_t) = \delta_t + \gamma\lambda\,\hat{A}_{\mathrm{GAE}}^\pi(\mathbf{s}_{t+1}, \mathbf{a}_{t+1})$$

（注：实战里把拟合 Critic 的回归目标也换成 $y_t^{(i)} = \hat{A}_{\mathrm{GAE}}^\pi(\mathbf{s}_t^{(i)}, \mathbf{a}_t^{(i)}) + \hat{V}_\phi^\pi(\mathbf{s}_t^{(i)})$ 称为 **TD($\lambda$) return**，通常比纯 1-step TD 目标更稳；并在送入策略梯度前对整批优势做标准化 $\bar{A}_t^{(i)} = (\hat{A}_t^{(i)} - \mu) / (\sigma + \varepsilon)$。这就是 **PPO 算法的前半块拼图**。）

## Off-Policy Actor-Critic: Replay Buffer, Q-Critics & Reparameterization

到目前为止，无论是 batch Actor-Critic 还是 GAE，都还是 **on-policy** 的——策略每次更新完，旧样本必须全部丢弃。为了提升样本效率，很自然会想：能不能像监督学习一样加一个 **Replay Buffer $\mathcal{R}$**，不断把历史转移 $(\mathbf{s}_i, \mathbf{a}_i, \mathbf{s}_i')$ 存进去、每次随机抽 mini-batch 来更新？

![[assets/lec06/slide_27.png]]

直接硬套会立刻撞上两个致命 Bug（图中红圈标出的两处）：
1. **Critic 目标错配**：Replay Buffer 里的转移 $(\mathbf{s}_i, \mathbf{a}_i, \mathbf{s}_i')$ 是由某个旧策略 $\bar{\pi}$ 采出来的。用 $y_i = r(\mathbf{s}_i, \mathbf{a}_i) + \gamma \hat{V}_\phi^\pi(\mathbf{s}_i')$ 拟合 $\hat{V}_\phi^\pi(\mathbf{s}_i)$，实际拟合出来的是 $\mathbb{E}_{\mathbf{a} \sim \bar{\pi}}[r + \gamma V^\pi(\mathbf{s}')]$，而不是当前最新策略 $\pi_\theta$ 的价值；
2. **Actor 动作错配**：策略梯度 $\nabla_\theta \log \pi_\theta(\mathbf{a}_i \mid \mathbf{s}_i)\hat{A}^\pi(\mathbf{s}_i, \mathbf{a}_i)$ 里的动作 $\mathbf{a}_i$ 同样来自旧策略 $\bar{\pi}$，而不是 $\pi_\theta$ 会选的动作。

**解法一：改学 Q-Function $\hat{Q}_\phi^\pi(\mathbf{s}, \mathbf{a})$ 修复 Critic！**
因为 $Q^\pi(\mathbf{s}_i, \mathbf{a}_i)$ 已经把当前动作 $\mathbf{a}_i$ 作为条件输入，只要给定 $(\mathbf{s}_i, \mathbf{a}_i)$，环境转移 $\mathbf{s}_i' \sim p(\cdot \mid \mathbf{s}_i, \mathbf{a}_i)$ 就与是谁采出 $\mathbf{a}_i$ 完全无关！至于下一步的动作 $\mathbf{a}_i'$，我们根本不用 buffer 里的旧动作，而是直接用**当前最新策略**采样 $\mathbf{a}_i' \sim \pi_\theta(\cdot \mid \mathbf{s}_i')$ 来算目标：

$$y_i = r(\mathbf{s}_i, \mathbf{a}_i) + \gamma\,\mathbb{E}_{\mathbf{a}' \sim \pi_\theta(\cdot \mid \mathbf{s}_i')}\!\left[\hat{Q}_\phi^\pi(\mathbf{s}_i', \mathbf{a}')\right] \approx r(\mathbf{s}_i, \mathbf{a}_i) + \gamma \hat{Q}_\phi^\pi(\mathbf{s}_i', \mathbf{a}_i'), \qquad \mathbf{a}_i' \sim \pi_\theta(\cdot \mid \mathbf{s}_i')$$

**解法二：用最新策略重采样动作修复 Actor，并引入 Reparameterization Trick！**
同样地，更新 Actor 时只从 buffer 里取出状态 $\mathbf{s}_i$，动作改由当前最新策略现采 $\mathbf{a}_i^\pi \sim \pi_\theta(\cdot \mid \mathbf{s}_i)$：

$$\nabla_\theta J(\theta) \approx \frac{1}{B}\sum_{i=1}^{B} \mathbb{E}_{\mathbf{a} \sim \pi_\theta(\cdot \mid \mathbf{s}_i)}\!\left[\nabla_\theta \log \pi_\theta(\mathbf{a} \mid \mathbf{s}_i)\,\hat{Q}_\phi^\pi(\mathbf{s}_i, \mathbf{a})\right]$$

（注：这里甚至可以直接用 $\hat{Q}_\phi^\pi$ 而省掉基线，因为 $\hat{Q}$ 可以从任意多内部样本免费查询，方差可控；唯一残留的近似是状态 $\mathbf{s}_i$ 来自历史策略的混合分布而非 $p_\theta(\mathbf{s})$，但直觉上只要策略在更宽的状态分布上都学会选最优动作，在 $p_\theta(\mathbf{s})$ 上自然也最优。）

更进一步观察上面的 Actor 目标：我们本质上是在求 $\nabla_\theta \mathbb{E}_{\mathbf{a} \sim \pi_\theta(\cdot \mid \mathbf{s}_i)}[\hat{Q}_\phi^\pi(\mathbf{s}_i, \mathbf{a})]$。与黑盒环境不同，**$\hat{Q}_\phi^\pi(\mathbf{s}, \mathbf{a})$ 是我们自己建的神经网络，对动作 $\mathbf{a}$ 完全可微！** 如果策略是连续高斯 $\pi_\theta(\mathbf{a}\mid\mathbf{s}) = \mathcal{N}(\mu_\theta(\mathbf{s}), \sigma_\theta(\mathbf{s})^2)$，可以用 **Reparameterization Trick** 把随机性剥离到标准正态噪声 $\epsilon \sim \mathcal{N}(0, \mathbf{I})$ 上：

$$\mathbf{a} = \mu_\theta(\mathbf{s}) + \sigma_\theta(\mathbf{s}) \odot \epsilon \quad\Longrightarrow\quad \nabla_\theta \mathbb{E}_{\mathbf{a} \sim \pi_\theta(\cdot \mid \mathbf{s})}\!\left[\hat{Q}_\phi^\pi(\mathbf{s}, \mathbf{a})\right] = \mathbb{E}_{\epsilon \sim \mathcal{N}(0, \mathbf{I})}\!\left[\nabla_\theta \hat{Q}_\phi^\pi\big(\mathbf{s}, \mu_\theta(\mathbf{s}) + \sigma_\theta(\mathbf{s}) \odot \epsilon\big)\right]$$

相比 score-function（$\nabla \log \pi$）估计量，重参数化路径梯度直接利用了 $\frac{\partial \hat{Q}_\phi^\pi}{\partial \mathbf{a}}$ 的一阶斜率信息，方差极低，通常单样本就够准（在 PyTorch 里调用 `.rsample()` 即可自动微分）。把这套 Off-Policy Reparameterized Actor-Critic 加上熵正则化与双 Q 技巧，就是现代连续控制之王 **Soft Actor-Critic (SAC)**。而如果干脆把 Actor 也扔掉、只留 Q-function 呢？这就是下一讲 [[07_Value_Based_RL]] 的主角。
