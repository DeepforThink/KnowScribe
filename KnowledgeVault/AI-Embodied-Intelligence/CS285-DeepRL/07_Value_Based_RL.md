---
title: "Lecture 7: Value-Based RL (Dynamic Programming, Fitted Q-Iteration & Convergence Theory)"
course: "UC Berkeley CS 185/285: Deep Reinforcement Learning (Spring 2026)"
instructor: "Sergey Levine"
sources:
  - "Official Slides (Spring 2026): https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/slides/lec-7.pdf"
  - "Official Video (Spring 2026): https://www.youtube.com/watch?v=PCOyNjwyFvk"
  - "Official Slides (Spring 2026, Theory Part 5): https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/slides/lec-8.pdf"
  - "Official Discussion Section 4 (Spring 2026): https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/sections/section-4.pdf"
tags:
  - cs285
  - reinforcement-learning
  - value-iteration
  - q-learning
  - bellman-operator
---

# Lecture 7: Value-Based RL

Course Hub: [[00_CS285_Course_Overview]] · Prev: [[06_Actor_Critic]] · Next: [[08_Q_Learning_in_Practice]]

上一讲结尾我们写出了基于 Replay Buffer 的 Off-Policy Q-function Actor-Critic：用 $y_i = r(\mathbf{s}_i, \mathbf{a}_i) + \gamma \mathbb{E}_{\mathbf{a}' \sim \pi_\theta}[\hat{Q}_\phi^\pi(\mathbf{s}_i', \mathbf{a}')]$ 拟合 Critic，再用策略梯度去追着 $\hat{Q}_\phi^\pi$ 改进 Actor。这一讲我们提出一个极大胆的简化：**既然手里已经有了 $Q(\mathbf{s}, \mathbf{a})$，干嘛还要单独训一个高方差的 Actor 网络？** 直接把策略定成贪心 $\arg\max$，去掉 Actor，我们就从 Actor-Critic 一脚跨进了 **Value-Based RL** 与 **Q-Learning** 的世界。

## Actor-Critic Without the Actor

如果强行把策略定义为对当前 Q 函数的确定性贪心策略：

$$\pi_\theta(\mathbf{a} \mid \mathbf{s}) = \begin{cases} 1 & \text{if } \mathbf{a} = \arg\max_{\mathbf{a}'} Q_\theta(\mathbf{s}, \mathbf{a}') \\ 0 & \text{otherwise} \end{cases}$$

那么 Off-Policy Actor-Critic 里的目标值期望 $\mathbb{E}_{\mathbf{a}' \sim \pi_\theta(\cdot \mid \mathbf{s}_i')}[Q_\theta(\mathbf{s}_i', \mathbf{a}')]$ 立刻坍缩成一个简单的取最大操作 $\max_{\mathbf{a}'} Q_\theta(\mathbf{s}_i', \mathbf{a}')$，整个算法只剩下三步：
1. 采集转移 $(\mathbf{s}_i, \mathbf{a}_i, r_i, \mathbf{s}_i')$ 存入 Replay Buffer；
2. 计算目标 $y_i = r(\mathbf{s}_i, \mathbf{a}_i) + \gamma \max_{\mathbf{a}'} Q_\theta(\mathbf{s}_i', \mathbf{a}')$；
3. 最小化回归损失 $\sum_i \|Q_\theta(\mathbf{s}_i, \mathbf{a}_i) - y_i\|^2$ 更新 $\theta$。

这就是 **Q-Learning** 的雏形。为了真正看透它为什么能工作、以及什么时候会彻底训崩，我们需要退回到经典的动态规划（Dynamic Programming）视角，一步步推导到深度函数逼近。

## Policy Iteration & Value Iteration

先假设环境转移概率 $p(\mathbf{s}' \mid \mathbf{s}, \mathbf{a})$ 已知，且状态空间 $\mathcal{S}$ 和动作空间 $\mathcal{A}$ 都很小、离散（Tabular 设定，比如 $16$ 个状态、$4$ 个动作，转移张量 $\mathcal{T}$ 维度为 $16 \times 16 \times 4$，$V^\pi(\mathbf{s})$ 可以完整存成一张表）。

经典的 **Policy Iteration** 交替执行两步：
1. **Policy Evaluation**：反复用 Bellman 期望备份迭代求解当前策略的价值表，直到收敛（确定性策略下记为 $\pi(\mathbf{s})$）：
   $$V^\pi(\mathbf{s}) \leftarrow r(\mathbf{s}, \pi(\mathbf{s})) + \gamma\,\mathbb{E}_{\mathbf{s}' \sim p(\cdot \mid \mathbf{s}, \pi(\mathbf{s}))}\!\left[V^\pi(\mathbf{s}')\right]$$
2. **Policy Improvement**：算出 $Q^\pi(\mathbf{s}, \mathbf{a}) = r(\mathbf{s}, \mathbf{a}) + \gamma\,\mathbb{E}_{\mathbf{s}' \sim p(\cdot \mid \mathbf{s}, \mathbf{a})}[V^\pi(\mathbf{s}')]$，令新策略贪心取最大：
   $$\pi'(\mathbf{s}) = \arg\max_{\mathbf{a}} Q^\pi(\mathbf{s}, \mathbf{a})$$

仔细看第二步：我们其实根本不需要把新策略 $\pi'$ 显式存下来，因为 $\pi'$ 在状态 $\mathbf{s}$ 下的新价值近似就是 $\max_{\mathbf{a}} Q(\mathbf{s}, \mathbf{a})$！把策略评估和策略改进直接揉成一步，就得到更简洁的 **Value Iteration（价值迭代）**：

$$\begin{aligned}
1.\quad & Q(\mathbf{s}, \mathbf{a}) \leftarrow r(\mathbf{s}, \mathbf{a}) + \gamma\,\mathbb{E}_{\mathbf{s}' \sim p(\cdot \mid \mathbf{s}, \mathbf{a})}\!\left[V(\mathbf{s}')\right] \\
2.\quad & V(\mathbf{s}) \leftarrow \max_{\mathbf{a}} Q(\mathbf{s}, \mathbf{a})
\end{aligned}$$

![[assets/lec07/slide_09.png]]

合并成一行就是经典的 Bellman 最优性更新：$V(\mathbf{s}) \leftarrow \max_{\mathbf{a}}\big(r(\mathbf{s}, \mathbf{a}) + \gamma\,\mathbb{E}_{\mathbf{s}' \sim p(\cdot \mid \mathbf{s}, \mathbf{a})}[V(\mathbf{s}')]\big)$。

## Fitted Value Iteration & Why V-Iteration Needs Dynamics

一旦离开迷你网格世界、进入真实高维问题，表格法会立刻死于**维度灾难（Curse of Dimensionality）**——例如一张 $200 \times 200$ 的 RGB 图像，可能的状态数高达 $|\mathcal{S}| = (255^3)^{200 \times 200}$，远超可观测宇宙的原子总数！

因此我们必须用参数化神经网络 $V_\theta(\mathbf{s})$ 替代查表，把 Value Iteration 改写为 **Fitted Value Iteration (FVI)**：
1. 对一批状态 $\mathbf{s}_i$ 计算目标：$y_i \leftarrow \max_{\mathbf{a}_i}\Big(r(\mathbf{s}_i, \mathbf{a}_i) + \gamma\,\mathbb{E}_{\mathbf{s}_i' \sim p(\cdot \mid \mathbf{s}_i, \mathbf{a}_i)}[V_\theta(\mathbf{s}_i')]\Big)$；
2. 监督回归拟合网络：$\theta \leftarrow \arg\min_\theta \frac{1}{2}\sum_i \|V_\theta(\mathbf{s}_i) - y_i\|^2$。

![[assets/lec07/slide_11.png]]

但 FVI 有一个**致命死穴**：在真实世界（无已知动力学模型 $p(\mathbf{s}'\mid\mathbf{s},\mathbf{a})$）中，第一步的 $\max_{\mathbf{a}_i}$ **根本算不出来**！为什么？因为要对同一个状态 $\mathbf{s}_i$ 比较所有候选动作 $\mathbf{a}_i$ 的好坏，你必须知道**在同一个状态 $\mathbf{s}_i$ 下分别执行动作 $\mathbf{a}^{(1)}, \mathbf{a}^{(2)}, \dots$ 会跳到什么不同的下一状态 $\mathbf{s}_i'$**。在真实物理世界里你不能把机器人倒带重来一遍试另一个动作——也就是说，**基于 $V(\mathbf{s})$ 的价值迭代天生依赖环境动力学模型（Model-Based）**。

## Fitted Q-Iteration (FQI): Model-Free & Off-Policy

破局的关键在于**把“$\max$ 技巧”从 $V(\mathbf{s})$ 搬到 $Q(\mathbf{s}, \mathbf{a})$ 上**！对比两者目标值的结构：
- $V$-iteration：$y_i = \max_{\mathbf{a}_i}\Big(r(\mathbf{s}_i, \mathbf{a}_i) + \gamma\,\mathbb{E}_{\mathbf{s}_i' \sim p(\cdot \mid \mathbf{s}_i, \mathbf{a}_i)}[V_\theta(\mathbf{s}_i')]\Big)$ —— $\max$ 在期望**外面**，必须模拟不同动作的结果；
- $Q$-iteration：$y_i = r(\mathbf{s}_i, \mathbf{a}_i) + \gamma\,\mathbb{E}_{\mathbf{s}_i' \sim p(\cdot \mid \mathbf{s}_i, \mathbf{a}_i)}\!\Big[\max_{\mathbf{a}_i'} Q_\theta(\mathbf{s}_i', \mathbf{a}_i')\Big]$ —— $\max$ 钻进了期望**里面**！

这个交换产生了魔法般的效果：对于单条已经观测到的转移 $(\mathbf{s}_i, \mathbf{a}_i, r_i, \mathbf{s}_i')$，我们用单样本 $\mathbf{s}_i'$ 近似外层转移期望，而里面的 $\max_{\mathbf{a}_i'} Q_\theta(\mathbf{s}_i', \mathbf{a}_i')$ **只需要在神经网络 $Q_\theta$ 上做前向查询，完全不需要和环境交互或知道转移动力学！** 由此得到完全 **Model-Free** 的 **Fitted Q-Iteration (FQI)**：
1. 用任意收集策略（behavior policy）采一批转移数据集 $\mathcal{D} = \{(\mathbf{s}_i, \mathbf{a}_i, r_i, \mathbf{s}_i')\}_{i=1}^N$；
2. 重复 $K$ 轮：
   - 计算目标：$y_i \leftarrow r(\mathbf{s}_i, \mathbf{a}_i) + \gamma \max_{\mathbf{a}_i'} Q_\theta(\mathbf{s}_i', \mathbf{a}_i')$；
   - 回归更新（做 $S$ 步梯度下降）：$\theta \leftarrow \arg\min_\theta \frac{1}{2}\sum_i \|Q_\theta(\mathbf{s}_i, \mathbf{a}_i) - y_i\|^2$。

![[assets/lec07/slide_16.png]]

为什么 FQI 还是严格 **Off-Policy** 的？看上图就能一眼看穿：
1. 一旦给定 $(\mathbf{s}_i, \mathbf{a}_i)$，环境吐出下一状态 $\mathbf{s}_i' \sim p(\cdot \mid \mathbf{s}_i, \mathbf{a}_i)$ 的过程与产生 $(\mathbf{s}_i, \mathbf{a}_i)$ 的旧收集策略 $\beta$ **完全独立**；
2. 目标值里的 $\max_{\mathbf{a}_i'} Q_\theta(\mathbf{s}_i', \mathbf{a}_i')$ 评估的是**最新贪心策略 $\pi'$** 在 $\mathbf{s}_i'$ 处的价值，与数据集中历史动作 $\mathbf{a}_i$ 毫无冲突。

从目标函数角度看，FQI 试图最小化数据集分布 $\beta$ 上的**均方 Bellman 最优性误差**：

$$\mathcal{E}(\theta) = \frac{1}{2}\mathbb{E}_{(\mathbf{s}, \mathbf{a}) \sim \beta}\!\left[\left(Q_\theta(\mathbf{s}, \mathbf{a}) - \Big[r(\mathbf{s}, \mathbf{a}) + \gamma\,\mathbb{E}_{\mathbf{s}'}\big[\max_{\mathbf{a}'} Q_\theta(\mathbf{s}', \mathbf{a}')\big]\Big]\right)^2\right]$$

如果数据覆盖所有 $(\mathbf{s}, \mathbf{a})$ 且 $\mathcal{E}(\theta) = 0$，则 $Q_\theta$ 满足 Bellman 最优性方程 $Q^\star(\mathbf{s}, \mathbf{a}) = r(\mathbf{s}, \mathbf{a}) + \gamma \mathbb{E}_{\mathbf{s}'}[\max_{\mathbf{a}'} Q^\star(\mathbf{s}', \mathbf{a}')]$，其对应的贪心策略 $\pi^\star(\mathbf{s}) = \arg\max_{\mathbf{a}} Q^\star(\mathbf{s}, \mathbf{a})$ 必然是全局最优策略！

## Online Q-Learning & Exploration

如果把 FQI 的数据集大小退化成 $N=1$、内层回归退化成 $S=1$ 步梯度更新，就得到经典的 **Online Q-Learning**：
1. 在环境里执行动作 $\mathbf{a}_i$，观测转移 $(\mathbf{s}_i, \mathbf{a}_i, r_i, \mathbf{s}_i')$；
2. 算目标 $y_i = r(\mathbf{s}_i, \mathbf{a}_i) + \gamma \max_{\mathbf{a}_i'} Q_\theta(\mathbf{s}_i', \mathbf{a}_i')$；
3. 半梯度更新（**不对 $y_i$ 求导**）：
   $$\theta \leftarrow \theta - \alpha\,\frac{d Q_\theta}{d\theta}(\mathbf{s}_i, \mathbf{a}_i)\big(Q_\theta(\mathbf{s}_i, \mathbf{a}_i) - y_i\big)$$

注意第 1 步怎么选动作 $\mathbf{a}_i$？如果训练刚开始就直接按确定性贪心策略 $\arg\max_{\mathbf{a}} Q_\theta(\mathbf{s}, \mathbf{a})$ 采样，由于随机初始化的 $Q_\theta$ 毫无意义，智能体可能永远死磕同一个烂动作、一辈子都发现不了高回报路径！得益于 Q-Learning 的 off-policy 特性，采样策略可以任意加入探索机制：
- **$\epsilon$-greedy**：以 $1-\epsilon$ 概率选贪心动作 $\arg\max_{\mathbf{a}} Q_\theta(\mathbf{s}_t, \mathbf{a}_t)$，以 $\epsilon$ 概率均匀随机探索其他动作（工程中通常让 $\epsilon$ 随训练从 $1.0$ 退火到 $0.01$）；
- **Boltzmann Exploration（Softmax 探索）**：按 Q 值指数分布采样 $\pi(\mathbf{a}_t \mid \mathbf{s}_t) \propto \exp\big(Q_\theta(\mathbf{s}_t, \mathbf{a}_t) / \tau\big)$，避免浪费太多时间在明显极差的动作上。

（注：如果你按上面 Online Q-Learning 甚至加上简单的 Replay Buffer 立刻写代码去跑深度神经网络，**几乎百分百训不出来**——具体工程解药见下一讲 [[08_Q_Learning_in_Practice]]。在此之前，先从理论上搞清为什么深度学习版的价值迭代本质上会失去收敛保证。）

## Convergence Theory: Bellman Contraction & The Deadly Triad

为什么 Tabular Value Iteration 稳如磐石，一换成神经网络的 FVI / FQI / Deep Q-Learning 就可能发散？这一节用算子理论给出完整证明（结合 Lecture 7 与 Lecture 8 Part 5）。

### 1. Bellman Optimality Operator Is an $\ell_\infty$-Contraction

把价值函数 $V$ 看作 $|\mathcal{S}|$ 维向量，把动作 $\mathbf{a}$ 对应的奖励向量记为 $r_{\mathbf{a}}$、状态转移矩阵记为 $\mathcal{T}_{\mathbf{a}}$（满足 $\mathcal{T}_{\mathbf{a}, i, j} = p(\mathbf{s}'=j \mid \mathbf{s}=i, \mathbf{a})$，每行非负且和为 $1$）。定义 **Bellman 最优性算子（Bellman Optimality Operator）** $\mathcal{B}$：

$$(\mathcal{B} V)(\mathbf{s}) = \max_{\mathbf{a}}\!\left(r(\mathbf{s}, \mathbf{a}) + \gamma \sum_{\mathbf{s}'} p(\mathbf{s}' \mid \mathbf{s}, \mathbf{a})\, V(\mathbf{s}')\right), \quad\text{简写为}\quad \mathcal{B} V = \max_{\mathbf{a}}\big(r_{\mathbf{a}} + \gamma \mathcal{T}_{\mathbf{a}} V\big)$$

于是 Tabular Value Iteration 就是反复施加算子 $V_{k+1} = \mathcal{B} V_k$，而最优价值函数 $V^\star$ 正是 $\mathcal{B}$ 的不动点（fixed point）：$\mathcal{B} V^\star = V^\star$。

**定理（$\mathcal{B}$ 是 $\ell_\infty$-范数下的 $\gamma$-压缩映射）**：对任意两个价值向量 $V, \bar{V} \in \mathbb{R}^{|\mathcal{S}|}$，当 $\gamma \in [0, 1)$ 时恒有

$$\|\mathcal{B} V - \mathcal{B} \bar{V}\|_\infty \le \gamma\,\|V - \bar{V}\|_\infty$$

**证明**：对任意状态 $\mathbf{s} \in \mathcal{S}$，利用不等式 $|\max_{\mathbf{a}} f(\mathbf{a}) - \max_{\mathbf{a}} g(\mathbf{a})| \le \max_{\mathbf{a}} |f(\mathbf{a}) - g(\mathbf{a})|$：

$$\begin{aligned}
\big|(\mathcal{B} V)(\mathbf{s}) - (\mathcal{B} \bar{V})(\mathbf{s})\big|
&= \left|\max_{\mathbf{a}}\!\Big(r(\mathbf{s}, \mathbf{a}) + \gamma \sum_{\mathbf{s}'} p(\mathbf{s}' \mid \mathbf{s}, \mathbf{a}) V(\mathbf{s}')\Big) - \max_{\mathbf{a}}\!\Big(r(\mathbf{s}, \mathbf{a}) + \gamma \sum_{\mathbf{s}'} p(\mathbf{s}' \mid \mathbf{s}, \mathbf{a}) \bar{V}(\mathbf{s}')\Big)\right| \\
&\le \max_{\mathbf{a}} \left|\gamma \sum_{\mathbf{s}'} p(\mathbf{s}' \mid \mathbf{s}, \mathbf{a})\big(V(\mathbf{s}') - \bar{V}(\mathbf{s}')\big)\right| \\
&\le \gamma \max_{\mathbf{a}} \sum_{\mathbf{s}'} p(\mathbf{s}' \mid \mathbf{s}, \mathbf{a})\,\big|V(\mathbf{s}') - \bar{V}(\mathbf{s}')\big| \\
&\le \gamma \max_{\mathbf{a}} \underbrace{\left(\sum_{\mathbf{s}'} p(\mathbf{s}' \mid \mathbf{s}, \mathbf{a})\right)}_{=\,1} \|V - \bar{V}\|_\infty = \gamma\,\|V - \bar{V}\|_\infty
\end{aligned}$$

对左边取 $\max_{\mathbf{s}}$ 即得 $\|\mathcal{B} V - \mathcal{B} \bar{V}\|_\infty \le \gamma \|V - \bar{V}\|_\infty$。同理，对 $Q$ 算子 $\mathcal{B} Q = r + \gamma \mathcal{T}\max_{\mathbf{a}'} Q$ 完全适用。

由 **Banach 不动点定理（Banach Fixed-Point Theorem）** 立得：$\mathcal{B}$ 存在**唯一**不动点 $V^\star$，且取 $\bar{V} = V^\star$ 有

$$\|\mathcal{B} V - V^\star\|_\infty = \|\mathcal{B} V - \mathcal{B} V^\star\|_\infty \le \gamma\,\|V - V^\star\|_\infty \quad\Longrightarrow\quad \|V_k - V^\star\|_\infty \le \gamma^k \|V_0 - V^\star\|_\infty \xrightarrow{k \to \infty} 0$$

也就是说，**Tabular Value Iteration 无论从哪里初始化，都保证以指数速率收敛到唯一的全局最优解 $V^\star$！**

### 2. Why Deep FVI / FQI Loses Convergence Guarantees: $\Pi \mathcal{B}$ Is Not a Contraction

现在把神经网络函数族记作流形 $\Omega = \{V_\theta : \theta \in \Theta\}$。Fitted Value Iteration 的第二步回归 $\theta \leftarrow \arg\min_\theta \frac{1}{2}\sum_i \|V_\theta(\mathbf{s}_i) - (\mathcal{B} V)(\mathbf{s}_i)\|^2$，在几何上等价于定义了一个**$\ell_2$-投影算子** $\Pi$：

$$\Pi V = \arg\min_{V' \in \Omega} \frac{1}{2}\|V' - V\|_2^2$$

因此，Fitted Value Iteration 和 Fitted Q-Iteration 实际上是在反复迭代复合算子：

$$V \leftarrow \Pi\mathcal{B} V \qquad\text{（或 } Q \leftarrow \Pi\mathcal{B} Q \text{）}$$

这里藏着整个深度强化学习最著名的理论警报：
- $\mathcal{B}$ 是关于 **$\ell_\infty$-范数**（最大误差）的压缩映射：$\|\mathcal{B} V - \mathcal{B} \bar{V}\|_\infty \le \gamma \|V - \bar{V}\|_\infty$；
- $\Pi$（在凸函数族上）是关于 **$\ell_2$-范数**（欧氏距离）的非扩张算子：$\|\Pi V - \Pi \bar{V}\|_2 \le \|V - \bar{V}\|_2$；
- **但是！两个不同范数下的压缩映射复合在一起，$\Pi\mathcal{B}$ 在任何范数下都不是压缩映射！**

几何直觉极其惊人（见下一讲 [[08_Q_Learning_in_Practice]] 的投影示意图）：即便 $\mathcal{B} V$ 在 $\ell_\infty$ 意义下严格拉近了与 $V^\star$ 的距离，把它正交投影（$\ell_2$）回函数子空间 $\Omega$ 之后，新的 $V' = \Pi\mathcal{B} V$ 在 $\ell_\infty$ 甚至 $\ell_2$ 意义下都可能**离 $V^\star$ 越来越远**，导致参数振荡甚至发散至无穷大！（一个更“悲伤的推论”：哪怕把 $\max$ 拿掉、只做 Actor-Critic 里固定策略的 Bellman 期望算子自举拟合，只要用了神经网络 $\Pi$，同样没有一般意义下的收敛保证。）

这正是 Sutton & Barto 著名的 **Deadly Triad（死亡三角）**：当以下三个要素同时出现时，价值函数学习就可能发散（典型反例见 Baird's Counterexample）：
1. **Function Approximation（函数逼近）**：引入投影算子 $\Pi$，更新一个状态的价值会牵连其他状态；
2. **Bootstrapping（自举）**：用自己还没学准的估计值 $\hat{Q}(\mathbf{s}', \mathbf{a}')$ 当回归目标；
3. **Off-Policy Training（离策略训练）**：采样分布 $\beta(\mathbf{s}, \mathbf{a})$ 与目标策略的状态访问分布不一致，导致 $\ell_2$ 投影加权失衡（按不同状态权重强行拟合，放大了 $\Pi\mathcal{B}$ 的扩张效应）。

理论不保证收敛，并不意味着不能用——只是意味着我们必须用一系列精巧的算法与工程机制去驯服这匹野马。下一讲 [[08_Q_Learning_in_Practice]] 我们就系统拆解 **DQN、Target Networks、Double Q-Learning、Multi-Step Returns 以及连续动作的 DDPG / TD3 / SAC**。
