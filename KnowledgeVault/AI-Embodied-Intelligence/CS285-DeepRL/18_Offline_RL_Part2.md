---
title: "Lecture 18: Offline Reinforcement Learning (Part 2: AWAC, IQL, CQL, Flow Q-Learning & Offline MBRL)"
course: "UC Berkeley CS 185/285: Deep Reinforcement Learning (Spring 2026)"
instructor: "Sergey Levine"
sources:
  - "Official Slides (Spring 2026): https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/slides/lec-18.pdf"
  - "Official Video (Spring 2026): https://www.youtube.com/watch?v=XVwSLpXEFjE"
  - "Official Discussion Section 9 (Spring 2026): https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/sections/section-9.pdf"
  - "Official Homework 5 (Spring 2026): https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/homeworks/hw5.pdf"
tags:
  - cs285
  - reinforcement-learning
  - offline-rl
  - awac
  - iql
  - cql
  - fql
  - mopo
  - combo
---

# Lecture 18: Offline Reinforcement Learning (Part 2)

Course Hub: [[00_CS285_Course_Overview]] · Prev: [[17_Offline_RL_Part1]] · Next: [[19_Exploration]]

上一讲我们诊断出了 Offline RL 的核心病灶——静态数据下 Bellman 备份与策略优化查询 OOD 动作引发的不可逆高估爆炸，并确立了**策略约束、样本内回避、悲观估值**三大药方。这一讲（深度结合官方 `section-9.pdf` 与 `hw5.pdf`）把每一剂药方落实到具体算法与完整数学推导上：从显式/隐式策略约束（**AC+BC / SAC+BC、BRAC、AWR / AWAC**），到零 OOD 查询的 **IQL**，再到具备严格下界保证的 **CQL**，最后直击 Spring 2026 前沿——**Offline-to-Online Finetuning**、表达力极强的**流/扩散策略（IDQL、FQL、DSRL）**以及**离线 Model-Based RL（MOPO / COMBO）**。

## Explicit Policy Constraints: BRAC & AC+BC (SAC+BC in HW5)

把上一讲的 KL 策略约束直接写进 Actor-Critic 里，有两种最直接的显式实现方式：

### 1. Modify the Actor Objective (Reverse KL vs. Forward KL / AC+BC)

把标准 Actor 目标 $\arg\max_\theta \sum_{\mathbf{s}_i\in\mathcal{D}} \mathbb{E}_{\mathbf{a}\sim\pi_\theta}[Q(\mathbf{s}_i, \mathbf{a})]$ 加上 KL 惩罚项：
- **1a（Reverse KL）**：
  $$\theta \leftarrow \arg\max_\theta \sum_{\mathbf{s}_i \in \mathcal{D}} \Big(\mathbb{E}_{\mathbf{a}\sim\pi_\theta(\cdot\mid\mathbf{s}_i)}\!\left[Q(\mathbf{s}_i, \mathbf{a}) + \lambda \log \pi_\beta(\mathbf{a} \mid \mathbf{s}_i)\right] + \lambda \mathcal{H}\!\left(\pi_\theta(\cdot \mid \mathbf{s}_i)\right)\Big)$$
  对高斯或离散策略来说熵项很好求导，但硬伤是必须先显式拟合行为策略密度 $\hat{\pi}_\beta$。
- **1b（Forward KL $\implies$ AC+BC，如 TD3+BC、SAC+BC）**：
  因为 $-D_{\mathrm{KL}}(\pi_\beta \| \pi_\theta) = \mathbb{E}_{\mathbf{a}\sim\pi_\beta}[\log \pi_\theta(\mathbf{a}\mid\mathbf{s})] + \text{const}$，去掉常数后，Actor 目标瞬间简化成**原 Off-Policy Actor Loss 直接加一个监督 Behavioral Cloning 损失**！
  $$\theta \leftarrow \arg\max_\theta \sum_{(\mathbf{s}_i, \mathbf{a}_i) \in \mathcal{D}} \Big(\mathbb{E}_{\mathbf{a}\sim\pi_\theta(\cdot\mid\mathbf{s}_i)}\!\left[Q(\mathbf{s}_i, \mathbf{a})\right] + \alpha \log \pi_\theta(\mathbf{a}_i \mid \mathbf{s}_i)\Big)$$

在 **HW5 Part 1** 的 **SAC+BC** 中，针对连续控制任务（OGBench `cube-single`、`antsoccer-arena`）进一步给出了极其干脆的实战配方（`hw5.pdf` Eq. 1–4）：
- **Critic 更新**：维护双 Q 网络 $Q_1, Q_2$ 及 Polyak 软更新目标网络 $\bar{Q}_1, \bar{Q}_2$，最小化 Bellman 误差：
  $$\mathcal{L}(Q) = \sum_{i=1}^{2} \mathbb{E}_{(\mathbf{s}, \mathbf{a}, r, \mathbf{s}')\sim\mathcal{D},\, \mathbf{a}'\sim\pi(\cdot\mid\mathbf{s}')}\!\left[\left(Q_i(\mathbf{s}, \mathbf{a}) - y\right)^2\right], \qquad y = r + \gamma \cdot \frac{1}{2}\sum_{j=1}^{2} \bar{Q}_j(\mathbf{s}', \mathbf{a}')$$
  （注：HW5 特意指出了两个偏离在线 SAC 的离线工程诀窍：① Bellman Target 里**去掉了熵项**；② 对双目标网络取**均值（average）而非最小值（min）**，实战里在离线数据上往往更稳更强！）
- **Actor 更新**：用重参数化采样 $\mathbf{a}_\pi \sim \pi(\cdot \mid \mathbf{s})$，把 Forward KL 化为归一化的 MSE BC 惩罚项，搭配对偶梯度下降自动调节熵系数 $\beta$（目标熵 $\bar{\mathcal{H}} = -|\mathcal{A}|/2$）：
  $$\mathcal{L}(\pi) = \mathbb{E}_{(\mathbf{s},\mathbf{a})\sim\mathcal{D},\, \mathbf{a}_\pi\sim\pi(\cdot\mid\mathbf{s})}\!\left[-\frac{1}{2}\sum_{i=1}^{2} Q_i(\mathbf{s}, \mathbf{a}_\pi) + \frac{\alpha}{|\mathcal{A}|}\|\mathbf{a} - \mathbf{a}_\pi\|_2^2 + \beta \log \pi(\mathbf{a}_\pi \mid \mathbf{s})\right]$$

AC+BC 简单到令人发指且上限极高，但致命痛点是 **BC 系数 $\alpha$ 极其敏感**（HW5 里 `cube-single` 要调到 $30 \sim 1000$，而 `antsoccer-arena` 只要 $1 \sim 30$；诊断秘诀是盯紧动作 MSE——最佳 $\alpha$ 通常落在 MSE 略高于纯 BC 最小值的甜蜜点上，同时检查 `q_min`/`q_max` 是否老老实实待在 $[-\frac{1}{1-\gamma}, 0]$ 之间没炸）。

### 2. Modify the Reward Function (BRAC)

仅改 Actor 目标只能管住当前这一步别跑偏；如果把惩罚直接写进奖励函数 $\bar{r}(\mathbf{s}, \mathbf{a}) = r(\mathbf{s}, \mathbf{a}) + \lambda \log \pi_\beta(\mathbf{a}\mid\mathbf{s})$（或在 Bellman Target 中扣除未来散度 $y_i = r_i + \gamma \mathbb{E}_{\mathbf{a}'\sim\pi_\theta}[\hat{Q}_\phi(\mathbf{s}_i', \mathbf{a}') - \lambda D(\pi_\theta(\cdot\mid\mathbf{s}_i'), \pi_\beta(\cdot\mid\mathbf{s}_i'))]$），就得到 **BRAC（Behavior Regularized Actor-Critic）**（Wu et al., 2019）。好处是连**未来的分布偏移**也一并计入价值，缺点同样是需要估计 $\pi_\beta$。

## Implicit Policy Constraints: AWR & AWAC (Complete Derivation)

有没有办法既享受 **Reverse KL（mode-seeking）** 的理论优雅，又像 Forward KL 一样**完全不用拟合 $\pi_\beta$**？**AWR（Advantage-Weighted Regression）**（Peng et al., 2019）与 **AWAC**（Nair et al., 2020）用拉格朗日对偶给出了教科书级的神来之笔！

### Step 1: Closed-Form Optimal Policy via Lagrange Duality

在给定状态 $\mathbf{s}$ 下，求解带 Reverse KL 约束的非参数优化问题：

$$\max_{\pi(\cdot \mid \mathbf{s})} \int \pi(\mathbf{a} \mid \mathbf{s})\, Q(\mathbf{s}, \mathbf{a})\, d\mathbf{a} \qquad \text{s.t.} \quad D_{\mathrm{KL}}\!\left(\pi(\cdot \mid \mathbf{s}) \,\|\, \pi_\beta(\cdot \mid \mathbf{s})\right) \le \epsilon, \quad \int \pi(\mathbf{a} \mid \mathbf{s})\, d\mathbf{a} = 1$$

构造拉格朗日函数（对偶变量 $\lambda > 0$ 和归一化乘子 $\eta$）：

$$\mathcal{L}(\pi, \lambda, \eta) = \int \pi(\mathbf{a} \mid \mathbf{s})\, Q(\mathbf{s}, \mathbf{a})\, d\mathbf{a} - \lambda\!\left(\int \pi(\mathbf{a} \mid \mathbf{s})\log\frac{\pi(\mathbf{a} \mid \mathbf{s})}{\pi_\beta(\mathbf{a} \mid \mathbf{s})}\, d\mathbf{a} - \epsilon\right) + \eta\!\left(1 - \int \pi(\mathbf{a} \mid \mathbf{s})\, d\mathbf{a}\right)$$

对泛函 $\pi(\mathbf{a} \mid \mathbf{s})$ 逐点求导并令其等于 $0$：

$$\frac{\partial \mathcal{L}}{\partial \pi(\mathbf{a} \mid \mathbf{s})} = Q(\mathbf{s}, \mathbf{a}) - \lambda \log \pi(\mathbf{a} \mid \mathbf{s}) + \lambda \log \pi_\beta(\mathbf{a} \mid \mathbf{s}) - \lambda - \eta = 0$$

移项解出 $\log \pi^\star(\mathbf{a} \mid \mathbf{s}) = \log \pi_\beta(\mathbf{a} \mid \mathbf{s}) + \frac{1}{\lambda} Q(\mathbf{s}, \mathbf{a}) - 1 - \frac{\eta}{\lambda}$，两边取指数并由 $\int \pi^\star(\mathbf{a}\mid\mathbf{s})\,d\mathbf{a} = 1$ 吸收归一化常数 $Z(\mathbf{s})$，即得精确闭式解：

$$\pi^\star(\mathbf{a} \mid \mathbf{s}) = \frac{1}{Z(\mathbf{s})}\,\pi_\beta(\mathbf{a} \mid \mathbf{s})\,\exp\!\left(\frac{1}{\lambda} Q(\mathbf{s}, \mathbf{a})\right) = \frac{1}{Z'(\mathbf{s})}\,\pi_\beta(\mathbf{a} \mid \mathbf{s})\,\exp\!\left(\frac{1}{\lambda} A(\mathbf{s}, \mathbf{a})\right)$$

（注：第二步利用了 $Q(\mathbf{s}, \mathbf{a}) = A(\mathbf{s}, \mathbf{a}) + V(\mathbf{s})$，把只依赖状态的 $\exp(V(\mathbf{s})/\lambda)$ 直接并入配分函数 $Z'(\mathbf{s})$。）

### Step 2: Project onto Parametric Policy $\pi_\theta$ via Forward KL

$\pi^\star$ 仍含未知的 $\pi_\beta$，无法直接采样。现在把参数化策略 $\pi_\theta$ 通过 **Forward KL** 投影到 $\pi^\star$ 上：

$$\begin{aligned}
\theta^\star &= \arg\min_\theta \mathbb{E}_{\mathbf{s} \sim \mathcal{D}}\!\left[D_{\mathrm{KL}}\!\left(\pi^\star(\cdot \mid \mathbf{s}) \,\|\, \pi_\theta(\cdot \mid \mathbf{s})\right)\right] \\
&= \arg\max_\theta \mathbb{E}_{\mathbf{s} \sim \mathcal{D}}\!\left[\int \underbrace{\pi_\beta(\mathbf{a} \mid \mathbf{s})}_{\text{合并成数据采样!}} \cdot \frac{1}{Z'(\mathbf{s})}\exp\!\left(\frac{1}{\lambda} A(\mathbf{s}, \mathbf{a})\right) \log \pi_\theta(\mathbf{a} \mid \mathbf{s})\, d\mathbf{a}\right] \\
&= \arg\max_\theta \mathbb{E}_{(\mathbf{s}, \mathbf{a}) \sim \mathcal{D}}\!\left[\frac{1}{Z'(\mathbf{s})}\exp\!\left(\frac{1}{\lambda} A(\mathbf{s}, \mathbf{a})\right) \log \pi_\theta(\mathbf{a} \mid \mathbf{s})\right]
\end{aligned}$$

魔术发生了：**$\pi_\beta(\mathbf{a} \mid \mathbf{s})$ 完美融入了数据集采样期望 $\mathbb{E}_{(\mathbf{s}, \mathbf{a})\sim\mathcal{D}}$ 中，全程压根不用拟合行为策略！** 实践中通常直接省掉只影响状态权重的 $Z'(\mathbf{s})$（不改变单状态最优动作分布），即得极其简洁的 **Weighted Maximum Likelihood（优势加权回归）**：

$$\theta \leftarrow \arg\max_\theta \mathbb{E}_{(\mathbf{s}, \mathbf{a}) \sim \mathcal{D}}\!\left[\exp\!\left(\frac{1}{\lambda} A(\mathbf{s}, \mathbf{a})\right) \log \pi_\theta(\mathbf{a} \mid \mathbf{s})\right]$$

（注：`section-9.pdf` 抛出了一个经典思考题：*“为什么不能把指数权重 $\exp(A/\lambda)$ 直接换成原始优势 $A(\mathbf{s}, \mathbf{a})$？”* 答案很简单：因为 $A$ 可以是**负数**！如果对差动作乘上负权重去最大化 $A \log \pi_\theta(\mathbf{a}\mid\mathbf{s})$，优化器会疯狂把 $\log \pi_\theta \to -\infty$，把分布概率质量挤到毫无数据支撑的极端 OOD 动作上，整个训练立刻崩盘；而指数权重恒正，只做“挑好动作多学、差动作少学”的加权监督学习！同时在工程上必须截断权重上限 $\min(e^{\alpha A}, M)$，如 HW5 取 $M=100$，防止单个离群大优势独占整个梯度。）

把 AWR 和 Critic 拼成完整算法就是 **AWAC**：
1. 用 $y_i = r(\mathbf{s}_i, \mathbf{a}_i) + \gamma \mathbb{E}_{\mathbf{a}'\sim\pi_\theta(\cdot\mid\mathbf{s}_i')}[\hat{Q}_\phi(\mathbf{s}_i', \mathbf{a}')]$ 更新 $Q_\phi$；
2. 拟合 $\hat{V}_\psi(\mathbf{s}_i) \approx \mathbb{E}_{\mathbf{a}\sim\pi_\theta}[\hat{Q}_\phi(\mathbf{s}_i, \mathbf{a})]$；
3. 用加权 MLE $\sum_i \exp\!\big(\frac{1}{\lambda}(\hat{Q}_\phi(\mathbf{s}_i, \mathbf{a}_i) - \hat{V}_\psi(\mathbf{s}_i))\big)\log \pi_\theta(\mathbf{a}_i \mid \mathbf{s}_i)$ 更新 $\pi_\theta$。

AWAC 调参比 AC+BC 省心很多，但它仍留着一个隐蔽尾巴——**第 1 步算 TD Target $y_i$ 时，依然查询了 $\mathbf{a}' \sim \pi_\theta(\cdot \mid \mathbf{s}_i')$！** 一旦 $\pi_\theta$ 泛化出一点点 OOD 动作，Q 值仍有可能暗中漂移。

## Implicit Q-Learning (IQL): Zero OOD Action Queries

有没有可能设计出一种算法，让**整个价值函数训练过程从头到尾连一次 OOD 动作都绝不查询**？这就是 **IQL（Implicit Q-Learning）**（Kostrikov, Nair & Levine, 2021）最令人拍案叫绝的创举。

最朴素的样本内备份（in-sample Bellman backup）是把 $\max_{\mathbf{a}' \in \mathcal{A}}$ 改成只在数据集里取最大值：

$$Q(\mathbf{s}, \mathbf{a}) \leftarrow r(\mathbf{s}, \mathbf{a}) + \gamma\,\mathbb{E}_{\mathbf{s}'}\!\left[\max_{\mathbf{a}':\, (\mathbf{s}', \mathbf{a}') \in \mathcal{D}} Q(\mathbf{s}', \mathbf{a}')\right]$$

但连续状态空间里每个状态 $\mathbf{s}'$ 在数据集中**几乎只出现过一次**，只有一个动作 $\mathbf{a}'$，直接取 $\max$ 毫无意义（退化成纯 SARSA，只评估 $\pi_\beta$ 自己而不做任何策略改进！）。

IQL 用两步绝妙变换化解了这个死结：

### Step 1: Decouple $\mathbf{s}'$ Expectation from $\max_{\mathbf{a}}$ via $V(\mathbf{s})$

引入一个独立的状态价值网络 $V_\psi(\mathbf{s})$，把 Bellman 备份拆成两个独立回归：
- $Q_\phi(\mathbf{s}, \mathbf{a})$ 只用 MSE 拟合 $r(\mathbf{s}, \mathbf{a}) + \gamma V_\psi(\mathbf{s}')$——完全不需要动作 $\mathbf{a}'$！
- $V_\psi(\mathbf{s})$ 专门负责从数据集 $(\mathbf{s}, \mathbf{a}) \sim \mathcal{D}$ 里**隐式估计支撑集上的最大 Q 值** $\max_{\mathbf{a} \in \Omega(\mathbf{s})} Q(\mathbf{s}, \mathbf{a})$，其中 $\Omega(\mathbf{s}) = \{\mathbf{a} : \pi_\beta(\mathbf{a} \mid \mathbf{s}) \ge \epsilon\}$。

### Step 2: Expectile Regression ($\ell_2^\tau$ Loss)

如果直接拿普通 MSE 训 $V_\psi(\mathbf{s})$：$\min_V \mathbb{E}_{(\mathbf{s},\mathbf{a})\sim\mathcal{D}}[(V(\mathbf{s}) - Q(\mathbf{s}, \mathbf{a}))^2]$，那学出来的只是条件均值 $\mathbb{E}_{\mathbf{a}\sim\pi_\beta}[Q(\mathbf{s}, \mathbf{a})] = V^{\pi_\beta}(\mathbf{s})$（比如好动作 $+10$、差动作 $-10$，均值是 $0$）。

IQL 把对称平方损失替换成了非对称的 **Expectile Regression（期望分位数回归）损失** $\ell_2^\tau$（参数 $\tau \in [0.5, 1)$）：

$$\mathcal{L}(V) = \mathbb{E}_{(\mathbf{s}, \mathbf{a}) \sim \mathcal{D}}\!\left[\ell_2^\tau\!\Big(V_\psi(\mathbf{s}) - \min_{i=1,2}\bar{Q}_i(\mathbf{s}, \mathbf{a})\Big)\right], \qquad \ell_2^\tau(x) = \left|\tau - \mathbb{I}(x > 0)\right| x^2 = \begin{cases}(1-\tau)\,x^2 & \text{if } x > 0 \;\;(V > Q) \\ \tau\,x^2 & \text{if } x \le 0 \;\;(V \le Q)\end{cases}$$

![[assets/lec18/slide_13.png]]

（注：读论文和代码时务必盯紧自变量符号！官方 `lec-18.pdf`、`section-9.pdf` 与 `hw5.pdf` 统一写成 $x = V(\mathbf{s}) - Q(\mathbf{s}, \mathbf{a})$，对应 $x > 0$ 即 $V > Q$ 时权重为较小的 $1-\tau$，$x \le 0$ 即 $V \le Q$ 时权重为较大的 $\tau$；而部分开源实现把参数反过来写成 $u = Q - V$，此时指示函数就变成 $\mathbb{I}(u < 0)$——不管怎么写，核心物理意义唯一：**对低估 $V < Q$ 施以重罚 $\tau$，对高估 $V > Q$ 施以轻罚 $1-\tau$！**）

我们两行就能严格验证 $\tau \to 1$ 时的极限行为：对单状态 $\mathbf{s}$ 固定，令目标期望关于标量 $v = V(\mathbf{s})$ 求导为 $0$：

$$\frac{d}{dv}\,\mathbb{E}_{\mathbf{a}\sim\pi_\beta}\!\left[\ell_2^\tau(v - Q)\right] = 2(1-\tau)\,\mathbb{E}\!\left[(v - Q)\,\mathbb{I}(v > Q)\right] + 2\tau\,\mathbb{E}\!\left[(v - Q)\,\mathbb{I}(v \le Q)\right] = 0$$

整理即得 $\frac{\mathbb{E}[(Q - v)_+]}{\mathbb{E}[(v - Q)_+]} = \frac{1-\tau}{\tau}$。当 $\tau = 0.5$ 时左右相等，$v = \mathbb{E}[Q]$（精确退化为 SARSA）；当 $\tau \to 1^-$ 时，右端趋近于 $0$，迫使 $\mathbb{E}[(Q - v)_+] \to 0$，于是 $v$ 严格收敛到条件分布的**上确界** $\operatorname{ess}\sup_{\mathbf{a} \in \Omega(\mathbf{s})} Q(\mathbf{s}, \mathbf{a})$！

靠着神经网络对相似状态 $\mathbf{s}$ 的泛化能力，即便每个 $\mathbf{s}$ 在数据里只有一个动作，Expectile Regression 依然能平滑地估计出该状态邻域内最优支撑动作的价值上限——图中左半边两个相近状态分别对应 $-10$ 和 $+10$，普通 MSE 算出 $V = 0$，而高 $\tau$ Expectile 轻松算出 $V \approx 9.7$！

### Complete IQL Algorithm (HW5 Part 2)

汇总 IQL 的三个损失函数（`hw5.pdf` Eq. 5–8）：

1. **Q-Function 更新**：
   $$\mathcal{L}(Q) = \sum_{i=1}^{2}\mathbb{E}_{(\mathbf{s}, \mathbf{a}, r, \mathbf{s}')\sim\mathcal{D}}\!\left[\left(Q_i(\mathbf{s}, \mathbf{a}) - r - \gamma V_\psi(\mathbf{s}')\right)^2\right]$$
2. **V-Function 更新**：
   $$\mathcal{L}(V) = \mathbb{E}_{(\mathbf{s}, \mathbf{a})\sim\mathcal{D}}\!\left[\ell_2^\tau\!\Big(V_\psi(\mathbf{s}) - \min_{i=1,2}\bar{Q}_i(\mathbf{s}, \mathbf{a})\Big)\right]$$
3. **Policy Extraction（独立提取，AWR）**：
   $$\mathcal{L}(\pi) = \mathbb{E}_{(\mathbf{s}, \mathbf{a})\sim\mathcal{D}}\!\left[-\min\!\left(e^{\alpha A(\mathbf{s}, \mathbf{a})},\, M\right)\log \pi_\theta(\mathbf{a} \mid \mathbf{s})\right], \qquad A(\mathbf{s}, \mathbf{a}) = \min_{i=1,2} Q_i(\mathbf{s}, \mathbf{a}) - V_\psi(\mathbf{s})$$

**IQL 最惊人的结构性质**：前两步里**压根没有出现过一次 $\pi_\theta$**！整个 Critic 训练与 Actor 完全解耦（甚至可以先把 $Q, V$ 训到完全收敛，最后再一口气提取策略），因此它名副其实叫“隐式 Q-Learning”而非传统 Actor-Critic。实战中 IQL 极度稳定、对超参 $(\tau, \alpha)$ 远不如 SAC+BC 敏感（HW5 固定 $\tau = 0.9$、只扫 $\alpha \in \{1, 3, 10\}$ 即可），唯一代价是在某些任务上纯 AWR 提取的渐近峰值略低于精调后的 AC+BC。

（注：一个容易忽略的理论前提——IQL 的 Expectile 回归把 $Q(\mathbf{s}, \mathbf{a})$ 里的随机性当成“选不同动作带来的随机性”，因此当环境转移 $p(\mathbf{s}'\mid \mathbf{s}, \mathbf{a})$ 本身高度随机时，高 $\tau$ 也会把“撞大运的随机好转移”当成好动作而引入乐观偏差；好在多数确定性或低噪机器人控制任务中影响很小。）

## Conservative Q-Learning (CQL): Provable Pessimistic Lower Bounds

第三条路线是 **Pessimism（悲观主义）**：既然 OOD 动作总被神经网络瞎高估，那我干脆在训练 $Q$ 时**直接把所有高冒头的 $Q$ 值一巴掌按下去**！这就是 **CQL（Conservative Q-Learning）**（Kumar et al., 2020）。

### Version 1 vs. Version 2: Push Down OOD, Push Up In-Distribution

最先想到的做法是在标准 Bellman 误差前加一项“压低最高 Q 值”的惩罚（取对抗分布 $\mu$ 专门寻找 $Q$ 值最高的地方按下去）：

$$\hat{Q}^\pi = \arg\min_Q \max_\mu \; \alpha\,\mathbb{E}_{\mathbf{s}\sim\mathcal{D},\, \mathbf{a}\sim\mu(\cdot\mid\mathbf{s})}[Q(\mathbf{s}, \mathbf{a})] + \frac{1}{2}\mathbb{E}_{(\mathbf{s},\mathbf{a},\mathbf{s}')\sim\mathcal{D}}\!\left[\left(Q(\mathbf{s}, \mathbf{a}) - \hat{\mathcal{B}}^\pi \bar{Q}(\mathbf{s}, \mathbf{a})\right)^2\right]$$

只要 $\alpha$ 足够大，这能保证**逐点下界** $\hat{Q}^\pi(\mathbf{s}, \mathbf{a}) \le Q^\pi(\mathbf{s}, \mathbf{a})$ 对所有 $(\mathbf{s}, \mathbf{a})$ 成立；但副作用是太悲观了——连数据里真实见过的好动作也被一并压低！

于是 CQL 祭出神来之笔（Version 2）：**在压低 $\mu$ 的同时，把数据集里真实采样动作的 $Q$ 值顶起来！**

$$\mathcal{L}_{\mathrm{CQL}}(Q) = \alpha\!\left(\underbrace{\mathbb{E}_{\mathbf{s}\sim\mathcal{D},\, \mathbf{a}\sim\mu(\cdot\mid\mathbf{s})}[Q(\mathbf{s}, \mathbf{a})]}_{\text{push down OOD / high-Q actions}} - \underbrace{\mathbb{E}_{(\mathbf{s}, \mathbf{a})\sim\mathcal{D}}[Q(\mathbf{s}, \mathbf{a})]}_{\text{push up in-distribution actions}}\right) + \frac{1}{2}\mathbb{E}_{(\mathbf{s},\mathbf{a},\mathbf{s}')\sim\mathcal{D}}\!\left[\left(Q(\mathbf{s}, \mathbf{a}) - \hat{\mathcal{B}}^\pi \bar{Q}(\mathbf{s}, \mathbf{a})\right)^2\right]$$

### Proof of the Expected Value Lower-Bound Property (and $\chi^2$-Divergence Equivalence!)

很多同学看到“加了一个把数据 $Q$ 值往上顶的负项”会疑惑：*“往上顶不会破坏保守下界吗？”* 我们用 4 行表格型推导彻底证明为什么它依然保下界（取 $\mu = \pi$，并令单步数据分布经验密度为 $\hat{\pi}_\beta(\mathbf{a}\mid\mathbf{s})$）：

1. 对给定 $(\mathbf{s}, \mathbf{a}) \in \mathcal{D}$，展开期望并令 $\frac{\partial \mathcal{L}_{\mathrm{CQL}}}{\partial Q(\mathbf{s}, \mathbf{a})} = 0$：
   $$\alpha\big(\pi(\mathbf{a}\mid\mathbf{s}) - \hat{\pi}_\beta(\mathbf{a}\mid\mathbf{s})\big) + \hat{\pi}_\beta(\mathbf{a}\mid\mathbf{s})\!\left(\hat{Q}^{k+1}(\mathbf{s}, \mathbf{a}) - \hat{\mathcal{B}}^\pi \hat{Q}^k(\mathbf{s}, \mathbf{a})\right) = 0$$
2. 两边同除以 $\hat{\pi}_\beta(\mathbf{a}\mid\mathbf{s})$，得到一步精确更新：
   $$\hat{Q}^{k+1}(\mathbf{s}, \mathbf{a}) = \hat{\mathcal{B}}^\pi \hat{Q}^k(\mathbf{s}, \mathbf{a}) - \alpha\!\left(\frac{\pi(\mathbf{a}\mid\mathbf{s})}{\hat{\pi}_\beta(\mathbf{a}\mid\mathbf{s})} - 1\right)$$
   注意：此时单个 $(\mathbf{s}, \mathbf{a})$ 如果满足 $\pi(\mathbf{a}\mid\mathbf{s}) < \hat{\pi}_\beta(\mathbf{a}\mid\mathbf{s})$，括号里是负数，确实可能出现 $\hat{Q}(\mathbf{s},\mathbf{a}) > Q(\mathbf{s},\mathbf{a})$（即**不再保证逐点下界**）。
3. 但对策略分布 $\mathbf{a} \sim \pi(\cdot \mid \mathbf{s})$ 求期望算状态价值 $\hat{V}^{k+1}(\mathbf{s}) = \mathbb{E}_{\mathbf{a}\sim\pi}[\hat{Q}^{k+1}(\mathbf{s}, \mathbf{a})]$：
   $$\hat{V}^{k+1}(\mathbf{s}) = \mathbb{E}_{\mathbf{a}\sim\pi}\!\left[\hat{\mathcal{B}}^\pi \hat{Q}^k(\mathbf{s}, \mathbf{a})\right] - \alpha \underbrace{\sum_{\mathbf{a}} \pi(\mathbf{a}\mid\mathbf{s})\!\left(\frac{\pi(\mathbf{a}\mid\mathbf{s})}{\hat{\pi}_\beta(\mathbf{a}\mid\mathbf{s})} - 1\right)}_{=\,\sum_{\mathbf{a}} \frac{(\pi(\mathbf{a}\mid\mathbf{s}) - \hat{\pi}_\beta(\mathbf{a}\mid\mathbf{s}))^2}{\hat{\pi}_\beta(\mathbf{a}\mid\mathbf{s})} \,=\, D_{\chi^2}(\pi \,\|\, \hat{\pi}_\beta) \,\ge\, 0}$$
4. 因为 $\chi^2$ 散度恒非负，对所有 $\mathbf{s} \in \mathcal{D}$ 都有单调悲观偏移，迭代至不动点（忽略采样误差，或只要 $\alpha$ 大于采样误差界）即证得**期望价值严格下界**：
   $$\mathbb{E}_{\mathbf{a}\sim\pi(\cdot\mid\mathbf{s})}\!\left[\hat{Q}^\pi(\mathbf{s}, \mathbf{a})\right] \le \mathbb{E}_{\mathbf{a}\sim\pi(\cdot\mid\mathbf{s})}\!\left[Q^\pi(\mathbf{s}, \mathbf{a})\right], \qquad \forall\,\mathbf{s} \in \mathcal{D}$$

（注：上面第 3 步顺便一箭双雕地证明了 `section-9.pdf` 末尾点出的深刻统一性——虽然 CQL 看起来像是在改 Critic、而 AC+BC/AWR 像是在改 Actor，但从数学不动点来看，**CQL 等价于给策略加上了 $\chi^2$-divergence 行为正则化**！）

### Practical CQL($\mathcal{H}$): Log-Sum-Exp Formulation

为了避免内层 $\max_\mu$ 每次都跑迭代优化，在 $\mathcal{L}_{\mathrm{CQL}}$ 里给 $\mu$ 加上**最大熵正则项** $-\mathcal{R}(\mu) = -\mathbb{E}_{\mathbf{s}\sim\mathcal{D}}[\mathcal{H}(\mu(\cdot\mid\mathbf{s}))]$。和前面 AWR 的拉格朗日推导完全同构，内层 $\max_\mu \big(\mathbb{E}_{\mathbf{a}\sim\mu}[Q(\mathbf{s},\mathbf{a})] + \mathcal{H}(\mu)\big)$ 直接给出闭式最优分布 $\mu^\star(\mathbf{a}\mid\mathbf{s}) \propto \exp(Q(\mathbf{s}, \mathbf{a}))$，代回即化为无比干净的 **Log-Sum-Exp**：

$$\max_\mu \Big(\mathbb{E}_{\mathbf{a}\sim\mu}[Q(\mathbf{s},\mathbf{a})] + \mathcal{H}(\mu(\cdot\mid\mathbf{s}))\Big) = \log \sum_{\mathbf{a}} \exp\!\big(Q(\mathbf{s}, \mathbf{a})\big)$$

- **离散动作空间**：直接遍历所有动作算 $\log\sum_{\mathbf{a}}\exp(Q(\mathbf{s}, \mathbf{a}))$，精确无误差；
- **连续动作空间**：从均匀分布和当前策略 $\pi_\theta$ 各采若干动作样本，用**重要性采样**估计 $\log \int \exp(Q(\mathbf{s}, \mathbf{a}))\,d\mathbf{a}$。训好保守的 $\hat{Q}$ 后，策略更新完全不需要额外约束——离散动作直接 $\arg\max_{\mathbf{a}} \hat{Q}$，连续动作直接常规梯度上升 $\theta \leftarrow \theta + \eta\nabla_\theta \sum_i \mathbb{E}_{\mathbf{a}\sim\pi_\theta}[\hat{Q}(\mathbf{s}_i, \mathbf{a})]$。

## Offline-to-Online RL & Expressive Flow/Diffusion Policies

在真实系统里，纯 Offline RL 往往只是第一步——我们真正渴望的是**先用离线数据把策略预训练到不错的安全水平，再放进真实环境做快速在线微调（Offline-to-Online RL）**。

但这里藏着一个极其棘手的根本矛盾（`lec-18.pdf` Slides 24–25）：
- **离线阶段**需要高度保守（贴近 $\pi_\beta$、悲观价值 $\hat{Q}^\pi \le Q^\pi$、在静态数据上做海量梯度步）；
- **在线阶段**需要彻底放开手脚（大幅超越 $\pi_\beta$、适度乐观的 $\hat{Q}^\pi \ge Q^\pi$ 驱动探索、迅速吸收新数据）。

直接拿预训练好的 CQL 切到在线微调，会出现惨不忍睹的**初期断崖暴跌**：

![[assets/lec18/slide_24.png]]

因为离线阶段把 $Q$ 值压得过度悲观（右图跌到 $-35$），一旦切入在线环境，前半段宝贵的在线步数全浪费在重新校准 $Q$ 值和把策略从暴跌中捞回来上。

### An Embarrassingly Effective Baseline: RLPD

Philip Ball, Laura Smith, Ilya Kostrikov & Sergey Levine (2023) 提出了一个 Sergey 自嘲“令人深感不爽却极难被打败”的基准 **RLPD**：
1. 维护两个独立的缓冲池：离线池 $\mathcal{D}_{\text{offline}}$ 和在线池 $\mathcal{D}_{\text{online}}$；
2. **彻底不做任何离线预训练**，从零随机初始化 Actor 和 Critic；
3. 直接跑标准高效在线 Off-Policy RL（高 UTD + LayerNorm + 集成 Critic），只不过**每一个训练 minibatch 都严格 50% 采自离线池、50% 采自在线池**！

### Why Expressive Generative Policies (Flow / Diffusion) Shine — FBRAC vs. IDQL, FQL & DSRL

近两年 Offline 与 Offline-to-Online RL 最大的突破口，竟然来自把单峰高斯策略换成**表达力极强的扩散/流匹配策略（Diffusion / Flow Matching Policies）**——因为离线行为数据天然高度多模态，单峰高斯会被硬生生扯成次优均值，而多模态生成策略不仅能精准锁住离线数据流形，在线微调时还能自然保持多模式探索！

但拿扩散/流模型当 RL 的 Actor 有个大坑：**难以直接计算对数概率梯度 $\nabla_\theta \log \pi_\theta(\mathbf{a}\mid\mathbf{s})$，如果走重参数化直接对 $Q(\mathbf{s}, \pi_v(\mathbf{s}, \mathbf{z}))$ 求导，就必须穿过整个 $F=10$ 步的 ODE/去噪积分链做 BPTT（Backpropagation Through Time）！** 这正是 **HW5 Part 4** 里先引入的朴素基线 **FBRAC**（把 SAC+BC 的 BC 项换成 Flow Matching 损失）的核心短板：反传要连乘 `(# layers) × (# ODE steps)` 个雅可比矩阵，既慢又极易梯度爆炸/消失。

Spring 2026 课程和 HW5 重点剖析了三种彻底绕开扩散/流 BPTT 的前沿解法：

1. **IDQL（Implicit Diffusion Q-Learning）**（Hansen-Estruch et al., 2023）：
   - 完全用 IQL 独立训好 Critic $\hat{Q}_\phi(\mathbf{s}, \mathbf{a})$（无 Actor）；
   - 用纯监督 BC 训一个扩散/流模型 $\pi_\theta(\mathbf{a}\mid\mathbf{s}) \approx \pi_\beta(\mathbf{a}\mid\mathbf{s})$；
   - 测试/决策时从 $\pi_\theta$ 采样 $K$ 个候选动作 $\{\mathbf{a}_1, \dots, \mathbf{a}_K\}$，直接挑 $\arg\max_k \hat{Q}_\phi(\mathbf{s}, \mathbf{a}_k)$！因为候选全来自 $\pi_\beta$ 拟合模型，天然无 OOD，但缺点是测试时要多采 $K$ 次且策略本身无法超越采样池。
2. **FQL（Flow Q-Learning）**（Park, Li & Levine, 2025 —— **HW5 Part 3 核心必做算法！**）：
   - 先用纯 Flow Matching 监督学习拟合行为流模型 $\pi_v(\mathbf{s}, \mathbf{z})$（通过 $F=10$ 步 Euler ODE 把噪声 $\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ 积分成动作）：
     $$\mathcal{L}(v) = \mathbb{E}_{(\mathbf{s},\mathbf{a})\sim\mathcal{D},\, \mathbf{z}\sim\mathcal{N}(\mathbf{0},\mathbf{I}),\, t\sim\mathrm{Unif}[0,1]}\!\left[\frac{1}{|\mathcal{A}|}\left\|v(\mathbf{s}, \tilde{\mathbf{a}}, t) - (\mathbf{a} - \mathbf{z})\right\|_2^2\right], \qquad \tilde{\mathbf{a}} = (1-t)\mathbf{z} + t\mathbf{a}$$
   - 接着**额外训一个单步普通前馈网络（one-step actor）** $\pi_\omega(\mathbf{s}, \mathbf{z})$，让它以同一份噪声 $\mathbf{z}$ 为输入，同时最大化 $Q$ 值并**蒸馏逼近冻结的行为流输出 $\operatorname{sg}(\pi_v(\mathbf{s}, \mathbf{z}))$**：
     $$\mathcal{L}(\pi_\omega) = \mathbb{E}_{(\mathbf{s},\mathbf{a})\sim\mathcal{D},\, \mathbf{z}\sim\mathcal{N}(\mathbf{0},\mathbf{I})}\!\left[-\frac{1}{2}\sum_{i=1}^{2} Q_i\big(\mathbf{s}, \pi_\omega(\mathbf{s}, \mathbf{z})\big) + \frac{\alpha}{|\mathcal{A}|}\left\|\pi_\omega(\mathbf{s}, \mathbf{z}) - \operatorname{sg}\!\big(\pi_v(\mathbf{s}, \mathbf{z})\big)\right\|_2^2\right]$$
   - Critic 的 Bellman 备份与最终部署全部使用单步策略 $\pi_\omega(\mathbf{s}, \mathbf{z})$！因为 $\pi_\omega$ 共享噪声输入 $\mathbf{z}$，它保留了完整的多模态表达力，又因为它是单步前馈网络，**彻底消灭了 BPTT**，推理速度也快了 10 倍！（注：HW5 特别提醒了两个极易踩坑的实现细节：① 喂给 $Q_i$ 的动作要 clip 到 $[-1, 1]$，但**蒸馏损失里的 $\pi_\omega(\mathbf{s}, \mathbf{z})$ 千万不能 clip**，否则越界动作梯度截断后永远拉不回来；② Bellman Target 同样要用双目标网络均值而非最小值，才能在 `antsoccer-arena` 突破 30%+ 成功率，远超单峰高斯 SAC+BC 和 IQL 的 5%！）
3. **DSRL（Diffusion Steering via RL）**（Wagenmaker et al., 2025）：
   - 把冻结的预训练扩散/流模型 $\pi_{\text{dp}}(\mathbf{s}, \mathbf{w})$ 当作环境的一部分包起来，**直接在高斯隐噪声空间 $\mathbf{w} \sim \pi^{\mathcal{W}}(\mathbf{s})$ 里跑高速在线 RL（如 SAC）**！因为任何合理的隐噪声 $\mathbf{w}$ 经过冻结扩散模型解码后都会精准落在离线数据动作流形内，彻底消除了 OOD 动作风险。

![[assets/lec18/slide_31.png]]

（注：顺带对比一下社区很火的 **Filtered BC** 与 **Decision Transformer / Return-Conditioned Supervised Learning, RCSL**——它们直接把目标回报 $R_t$ 作为条件输入做纯监督模仿学习，优点是完全避开了 Q-Learning 的发散与调参噩梦；但本质短板也很硬：因为没有 Bellman 动态规划备份，**它们做不到真正的轨迹拼接（Stitching）**，且在随机环境里把条件设成“理想高回报”会误把“靠运气赢的鲁莽动作”当成最优解，而 IQL / FQL 这类真正做动态规划的方法在需要 stitching 的长程任务如 `antmaze` / `antsoccer` 上优势碾压。）

## Model-Based Offline RL: MOPO / MOReL & COMBO

最后把前两讲的 Model-Based RL 和 Offline RL 拼在一起：我们当然也可以先在静态离线数据集 $\mathcal{D}$ 上训出概率集成动力学模型 $\hat{p}_\phi(\mathbf{s}_{t+1} \mid \mathbf{s}_t, \mathbf{a}_t)$，再用 MBPO 式的短分支 rollout 造出额外数据去提升泛化。但离线设定下没有环境纠偏——一旦模型分支飘进 OOD 状态，模型的回答纯属胡编乱造，策略照样会把模型钻穿！

针对离线世界模型，有两条互补的经典解法：

### 1. MOPO & MOReL: Uncertainty-Penalized Rewards

**MOPO（Model-Based Offline Policy Optimization）**（Yu et al., 2020；同期工作 **MOReL**，Kidambi et al., 2020）直接调用 Lecture 15 的集成不确定性 $u(\mathbf{s}, \mathbf{a})$（例如 Bootstrap Ensemble 预测方差/分歧度），给模型推演出的每一步奖励扣上一笔悲观税：

$$\tilde{r}(\mathbf{s}, \mathbf{a}) = \hat{r}(\mathbf{s}, \mathbf{a}) - \lambda\, u(\mathbf{s}, \mathbf{a})$$

然后直接在这个“带惩罚的悲观 MDP”里运行任意现成 MBRL 算法（如 MBPO）。优点是实现极其直观；硬伤在于**深度神经网络集成的不确定性估计未必处处精准校准**，万一在某个 OOD 区域集成成员凑巧错到一块儿去了（$u \approx 0$），策略照样钻空子。

### 2. COMBO: Conservative Offline Model-Based Policy Optimization

**COMBO**（Yu, Kumar et al., 2021）干脆把 **CQL** 的保守机制无缝嫁接到 **MBPO** 上，**彻底省去了手工设计不确定性度量 $u(\mathbf{s}, \mathbf{a})$ 的麻烦**：

$$\hat{Q}^{k+1} \leftarrow \arg\min_Q \; \beta\!\left(\underbrace{\mathbb{E}_{(\mathbf{s},\mathbf{a})\sim \rho(\mathbf{s},\mathbf{a})}[Q(\mathbf{s}, \mathbf{a})]}_{\text{push down model-generated rollouts}} - \underbrace{\mathbb{E}_{(\mathbf{s},\mathbf{a})\sim \mathcal{D}}[Q(\mathbf{s}, \mathbf{a})]}_{\text{push up real offline data}}\right) + \frac{1}{2}\mathbb{E}_{(\mathbf{s},\mathbf{a},\mathbf{s}')\sim d_f}\!\left[\left(Q(\mathbf{s}, \mathbf{a}) - \hat{\mathcal{B}}^\pi \hat{Q}^k(\mathbf{s}, \mathbf{a})\right)^2\right]$$

其中 $\rho(\mathbf{s}, \mathbf{a})$ 是动力学模型推演出的虚拟状态-动作分布，$d_f$ 是真实数据 $\mathcal{D}$ 与模型数据的混合分布。直觉极其通透：只要模型生成了明显偏离真实数据分布的幻觉状态-动作对，CQL 的第一项就会毫不留情地把它按到谷底；而只要模型生成的分支落在真实流形邻域内、与数据一致，就能安全地提供宝贵的反事实信息与泛化增益！

至此，我们把 Model-Based RL 与 Offline RL 这两条追求极致数据利用率的战线彻底打通。但在前两讲里我们反复留了一个悬念：离线时我们需要**悲观（pessimism）**来避开未知，可一旦回到在线世界、面对几乎没有奖励提示的陌生迷宫时，智能体反而必须拥抱**乐观（optimism）**去主动探路——下一讲 [[19_Exploration]] 我们正式进入强化学习最迷人的篇章之一：**Exploration（探索）**。
