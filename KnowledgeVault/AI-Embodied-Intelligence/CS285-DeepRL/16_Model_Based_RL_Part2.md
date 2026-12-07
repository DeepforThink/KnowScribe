---
title: "Lecture 16: Model-Based RL (Part 2: Planning, MPC, Dyna/MBPO & Latent World Models)"
course: "UC Berkeley CS 185/285: Deep Reinforcement Learning (Spring 2026)"
instructor: "Sergey Levine"
sources:
  - "Official Slides (Spring 2026): https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/slides/lec-16.pdf"
  - "Official Video (Spring 2026): https://www.youtube.com/watch?v=fgSHHNhoLDs"
  - "Official Discussion Section 8 (Spring 2026): https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/sections/section-8.pdf"
tags:
  - cs285
  - reinforcement-learning
  - model-based-rl
  - mpc
  - cem
  - lqr
  - dyna
  - mbpo
  - world-models
---

# Lecture 16: Model-Based RL (Part 2)

Course Hub: [[00_CS285_Course_Overview]] · Prev: [[15_Model_Based_RL_Part1]] · Next: [[17_Offline_RL_Part1]]

上一讲我们解决了“怎么学出一个知道自己哪里不懂的动力学模型”（概率集成 Bootstrap Ensembles）。这一讲直奔核心问题：**手里有了模型 $p_\phi(\mathbf{s}_{t+1} \mid \mathbf{s}_t, \mathbf{a}_t)$ 之后，到底该怎么用它做决策？** 整讲沿着三条主线层层推进：先看完全不学策略、直接拿模型做**在线规划与控制（Planning & MPC）**；再看用模型去**训练闭环策略（Pathwise Backprop vs. Dyna / MBPO）**；最后解决高维图像观测下的模型表示难题——**隐空间世界模型（Latent State Space Models）**。

## Planning with Models: Open-Loop, Closed-Loop & MPC

如果我们压根不训练参数化策略 $\pi_\theta$，而是每次站在当前状态 $\mathbf{s}_1$ 时，直接用学到的模型“在脑海里推演未来动作序列”，这就是 **Planning / Optimal Control**。根据环境随机性和反馈方式，存在三种完全不同的设定：

1. **Deterministic Open-Loop**：转移确定 $\mathbf{s}_{t+1} = f(\mathbf{s}_t, \mathbf{a}_t)$，直接求解最优动作序列：
   $$\mathbf{a}_1, \dots, \mathbf{a}_T = \arg\max_{\mathbf{a}_1, \dots, \mathbf{a}_T} \sum_{t=1}^{T} r(\mathbf{s}_t, \mathbf{a}_t) \qquad \text{s.t.} \quad \mathbf{s}_{t+1} = f(\mathbf{s}_t, \mathbf{a}_t)$$
   （注：`lec-16.pdf` Slide 4 约束处有个笔误写成了 $\mathbf{a}_{t+1} = f(\mathbf{s}_t, \mathbf{a}_t)$，严格应为 $\mathbf{s}_{t+1} = f(\mathbf{s}_t, \mathbf{a}_t)$。）
2. **Stochastic Open-Loop**：转移随机 $p(\mathbf{s}_{1:T} \mid \mathbf{a}_{1:T}) = p(\mathbf{s}_1)\prod_{t=1}^{T-1} p(\mathbf{s}_{t+1}\mid \mathbf{s}_t, \mathbf{a}_t)$，一次性选定整串动作最大化期望回报：
   $$\mathbf{a}_1, \dots, \mathbf{a}_T = \arg\max_{\mathbf{a}_1, \dots, \mathbf{a}_T} \mathbb{E}\!\left[\sum_{t=1}^{T} r(\mathbf{s}_t, \mathbf{a}_t) \,\middle|\, \mathbf{a}_1, \dots, \mathbf{a}_T\right]$$
   为什么它在随机环境里**严格次优**？因为动作序列在 $t=1$ 时就被写死了，后续不管真实世界被噪声吹偏到哪儿，智能体都蒙着眼硬把原计划执行到底，没法根据中途观测到的状态纠偏！
3. **Stochastic Closed-Loop**：优化的是带状态反馈的策略 $\pi(\mathbf{a}_t \mid \mathbf{s}_t)$，每一步都能看一眼最新状态 $\mathbf{s}_t$ 再出招：
   $$\pi^\star = \arg\max_{\pi} \; \mathbb{E}_{\tau \sim p_\pi(\tau)}\!\left[\sum_{t=1}^{T} r(\mathbf{s}_t, \mathbf{a}_t)\right], \qquad p_\pi(\tau) = p(\mathbf{s}_1)\prod_{t=1}^{T} \pi(\mathbf{a}_t \mid \mathbf{s}_t)\, p(\mathbf{s}_{t+1} \mid \mathbf{s}_t, \mathbf{a}_t)$$

![[assets/lec16/slide_06.png]]

但在机器人控制里有一个极其漂亮的工程桥梁——**Model Predictive Control (MPC)**，能直接把任何廉价的开环规划器升级成抗干扰的闭环控制器：
1. 在当前真实状态 $\mathbf{s}_t$ 下，用开环规划器规划未来 $H$ 步的最优动作序列 $\mathbf{a}_t, \mathbf{a}_{t+1}, \dots, \mathbf{a}_{t+H-1}$；
2. **只执行第一步动作 $\mathbf{a}_t$**，把后面的计划全扔掉；
3. 从真实环境观测到真正落脚的新状态 $\mathbf{s}_{t+1}$（并把 $(\mathbf{s}_t, \mathbf{a}_t, \mathbf{s}_{t+1})$ 存进数据集 $\mathcal{D}$，每隔 $N$ 步重训模型）；
4. 站在 $\mathbf{s}_{t+1}$ 重新规划！

这就是经典教材里常说的 **MBRL v1.5 / v2.0（迭代模型学习 + MPC）**。哪怕模型在 10 步之后误差很大，只要前 1~2 步足够准，MPC 每一步都会借助真实状态反馈把累积误差清零；而且规划器只需规划有限短视界 $H$，大大降低了单次优化的难度。

## Stochastic Optimization: Random Shooting, CEM, MPPI & PETS

把动作序列打包成一个向量 $\mathbf{A} = (\mathbf{a}_1, \dots, \mathbf{a}_H)$，开环规划抽象为一个纯粹的黑盒优化问题 $\mathbf{A}^\star = \arg\max_{\mathbf{A}} J(\mathbf{A})$。最常用的无梯度随机优化方法有三种：

- **Random Shooting（随机打靶法）**：从简单分布（如均匀分布或高斯）里并行采样 $N$ 条候选动作序列 $\mathbf{A}^{(1)}, \dots, \mathbf{A}^{(N)}$，用模型分别推演算出 $J(\mathbf{A}^{(i)})$，直接挑得分最高的那一条 $\arg\max_i J(\mathbf{A}^{(i)})$。
- **Cross-Entropy Method (CEM)**：Random Shooting 每次都在盲猜，CEM 把它变成迭代聚焦搜索：
  1. 初始化动作序列分布 $p(\mathbf{A})$（通常取对角高斯 $\mathcal{N}(\boldsymbol{\mu}, \mathrm{diag}(\boldsymbol{\sigma}^2))$）；
  2. 从 $p(\mathbf{A})$ 采样 $N$ 条序列并评估 $J(\mathbf{A}^{(1)}), \dots, J(\mathbf{A}^{(N)})$；
  3. 挑出得分最高的 $M$ 条 **elite（精英）**序列 $\mathbf{A}^{(i_1)}, \dots, \mathbf{A}^{(i_M)}$（$M < N$）；
  4. 用这 $M$ 条精英序列的样本均值与方差重新拟合 $p(\mathbf{A})$（实践中常加动量平滑更新），循环几轮直至收敛。
  （注：CEM 加上协方差自适应与搜索路径动量就是 **CMA-ES**；如果不硬截断前 $M$ 名，而是对所有 $N$ 条轨迹按指数回报权重 $w_i \propto \exp(\gamma J(\mathbf{A}^{(i)}))$ 加权更新均值 $\boldsymbol{\mu} \leftarrow \frac{\sum_i w_i \mathbf{A}^{(i)}}{\sum_i w_i}$，就得到信息论路径积分控制 **MPPI**——平滑性更好，常用于灵巧手和高速赛车控制。）

**优缺点极其鲜明**：Random Shooting / CEM 极其简单、天然支持 GPU 大规模并行（几千条轨迹一次前向传播就推演完了）；但硬伤是**维度灾难（harsh dimensionality limit）**——搜索空间维度是 $|\mathcal{A}| \times H$，动作维度或视界稍微拉长，采样密度就指数级崩塌。

### Planning with Uncertainty: Ensemble Trajectory Sampling (PETS)

当模型是上一讲学的概率集成（Bootstrap Ensemble）$\{p_{\theta_1}, \dots, p_{\theta_N}\}$ 时，怎么把 Epistemic 和 Aleatoric 不确定性融入 CEM 评估？对于每一条候选动作序列 $\mathbf{a}_1, \dots, \mathbf{a}_H$，采用 **Trajectory Sampling**（Chua et al., PETS）：

1. 从参数后验采样一个模型成员 $\theta_i \sim p(\theta \mid \mathcal{D})$（即从集成里随机挑一个网络）；
2. 沿着时间步 $t = 1, \dots, H$ 依次采样下一状态 $\mathbf{s}_{t+1, i} \sim p(\mathbf{s}_{t+1} \mid \mathbf{s}_{t,i}, \mathbf{a}_t, \theta_i)$（对于确定性集成则是 $\mathbf{s}_{t+1,i} = f_i(\mathbf{s}_{t,i}, \mathbf{a}_t)$）；
3. 计算整条粒子轨迹回报 $R_i = \sum_{t=1}^H r(\mathbf{s}_{t,i}, \mathbf{a}_t)$；
4. 重复采样 $P$ 个粒子取平均作为该动作序列的评估值：
   $$J(\mathbf{a}_1, \dots, \mathbf{a}_H) = \frac{1}{P} \sum_{i=1}^{P} \sum_{t=1}^{H} r(\mathbf{s}_{t,i}, \mathbf{a}_t)$$

（注：Nagabandi et al. 2019 的灵巧手转 Baoding 球实验正是用这种“概率集成 + 类似 MPPI/CEM 的 MPC”，只用几小时真机交互就学会了极难的高维手内操作。）

## Gradient-Based Trajectory Optimization: LQR & iLQR / DDP

在 Slide 11 中 Sergey 也提到了当动作维度高、动力学连续光滑时，无梯度采样会被维度灾难卡死，此时需要**基于梯度的连续轨迹优化（Continuous Trajectory Optimization）**——其中理论基石是 **LQR（Linear Quadratic Regulator）**，以及非线性推广 **iLQR / DDP**。

### Exact Finite-Horizon LQR (Backward Riccati Recursion)

假设系统动力学是（时变）仿射线性函数，且每步代价（习惯上写成最小化 cost $c = -r$）是二次型：

$$\mathbf{s}_{t+1} = \mathbf{F}_t \begin{bmatrix} \mathbf{s}_t \\ \mathbf{a}_t \end{bmatrix} + \mathbf{f}_t, \qquad c(\mathbf{s}_t, \mathbf{a}_t) = \frac{1}{2} \begin{bmatrix} \mathbf{s}_t \\ \mathbf{a}_t \end{bmatrix}^\top \mathbf{C}_t \begin{bmatrix} \mathbf{s}_t \\ \mathbf{a}_t \end{bmatrix} + \begin{bmatrix} \mathbf{s}_t \\ \mathbf{a}_t \end{bmatrix}^\top \mathbf{c}_t$$

把矩阵按状态与动作分块：$\mathbf{F}_t = [\mathbf{F}_{\mathbf{s},t}\;\; \mathbf{F}_{\mathbf{a},t}]$，$\mathbf{C}_t = \begin{bmatrix}\mathbf{C}_{\mathbf{s}\mathbf{s},t} & \mathbf{C}_{\mathbf{s}\mathbf{a},t} \\ \mathbf{C}_{\mathbf{a}\mathbf{s},t} & \mathbf{C}_{\mathbf{a}\mathbf{a},t}\end{bmatrix}$，$\mathbf{c}_t = \begin{bmatrix}\mathbf{c}_{\mathbf{s},t} \\ \mathbf{c}_{\mathbf{a},t}\end{bmatrix}$。

神奇之处在于：**LQR 的最优未来总代价 $V_t(\mathbf{s}_t)$ 永远是一个二次函数** $V_t(\mathbf{s}_t) = \frac{1}{2}\mathbf{s}_t^\top \mathbf{V}_t \mathbf{s}_t + \mathbf{s}_t^\top \mathbf{v}_t + \text{const}$！我们从终点 $t = H$ 往回做动态规划（**Backward Riccati Recursion**）：

1. 将 $V_{t+1}(\mathbf{s}_{t+1}) = V_{t+1}(\mathbf{F}_t[\mathbf{s}_t;\mathbf{a}_t] + \mathbf{f}_t)$ 代入 Bellman 方程 $Q_t(\mathbf{s}_t, \mathbf{a}_t) = c(\mathbf{s}_t, \mathbf{a}_t) + V_{t+1}(\mathbf{s}_{t+1})$，得到 $Q_t$ 的二次系数与一次系数：
   $$\mathbf{Q}_t = \mathbf{C}_t + \mathbf{F}_t^\top \mathbf{V}_{t+1} \mathbf{F}_t, \qquad \mathbf{q}_t = \mathbf{c}_t + \mathbf{F}_t^\top \mathbf{V}_{t+1} \mathbf{f}_t + \mathbf{F}_t^\top \mathbf{v}_{t+1}$$
2. 对 $Q_t(\mathbf{s}_t, \mathbf{a}_t)$ 关于 $\mathbf{a}_t$ 求导并令其为 $0$：
   $$\nabla_{\mathbf{a}_t} Q_t(\mathbf{s}_t, \mathbf{a}_t) = \mathbf{Q}_{\mathbf{a}\mathbf{s},t}\mathbf{s}_t + \mathbf{Q}_{\mathbf{a}\mathbf{a},t}\mathbf{a}_t + \mathbf{q}_{\mathbf{a},t} = \mathbf{0}$$
   立刻解出闭环线性反馈控制律（只要 $\mathbf{Q}_{\mathbf{a}\mathbf{a},t} \succ 0$）：
   $$\mathbf{a}_t^\star = \mathbf{K}_t \mathbf{s}_t + \mathbf{k}_t, \qquad \mathbf{K}_t = -\mathbf{Q}_{\mathbf{a}\mathbf{a},t}^{-1}\mathbf{Q}_{\mathbf{a}\mathbf{s},t}, \qquad \mathbf{k}_t = -\mathbf{Q}_{\mathbf{a}\mathbf{a},t}^{-1}\mathbf{q}_{\mathbf{a},t}$$
3. 把 $\mathbf{a}_t^\star = \mathbf{K}_t \mathbf{s}_t + \mathbf{k}_t$ 代回 $Q_t(\mathbf{s}_t, \mathbf{a}_t^\star) = V_t(\mathbf{s}_t)$，直接得到上一时刻的价值矩阵递推（利用 $\mathbf{Q}_{\mathbf{a}\mathbf{a},t}\mathbf{K}_t = -\mathbf{Q}_{\mathbf{a}\mathbf{s},t}$ 化简）：
   $$\mathbf{V}_t = \mathbf{Q}_{\mathbf{s}\mathbf{s},t} + \mathbf{Q}_{\mathbf{s}\mathbf{a},t}\mathbf{K}_t, \qquad \mathbf{v}_t = \mathbf{q}_{\mathbf{s},t} + \mathbf{Q}_{\mathbf{s}\mathbf{a},t}\mathbf{k}_t$$

算完从 $t=H$ 到 $t=1$ 的全部 $(\mathbf{K}_t, \mathbf{k}_t)$ 后，再做一次前向滚推（Forward Pass）即可得到精确全局最优闭环轨迹！而且如果转移加上零均值加性高斯噪声 $\mathbf{s}_{t+1} = \mathbf{F}_t[\mathbf{s}_t;\mathbf{a}_t] + \mathbf{f}_t + \boldsymbol{\epsilon}_t$，噪声项在期望里只贡献一个与动作无关的常数 $\frac{1}{2}\mathrm{tr}(\mathbf{V}_{t+1}\Sigma_{\epsilon})$，**最优控制律 $(\mathbf{K}_t, \mathbf{k}_t)$ 居然一模一样**（这就是控制论里著名的 Certainty Equivalence Principle）。

### Nonlinear Extension: iLQR & DDP

真实动力学 $f(\mathbf{s}_t, \mathbf{a}_t)$ 和代价 $c(\mathbf{s}_t, \mathbf{a}_t)$ 都是非线性的怎么办？**iLQR（Iterative LQR）**的思路就是把牛顿法搬到轨迹空间里：
1. 围绕当前名义轨迹 $(\hat{\mathbf{s}}_{1:H}, \hat{\mathbf{a}}_{1:H})$，对动力学做一阶泰勒展开（线性化），对代价做二阶泰勒展开（二次化），构造出关于偏差 $\delta \mathbf{s}_t = \mathbf{s}_t - \hat{\mathbf{s}}_t, \; \delta \mathbf{a}_t = \mathbf{a}_t - \hat{\mathbf{a}}_t$ 的局部 LQR 问题；
2. 跑一次 LQR Backward Pass 求出增量反馈增益 $(\mathbf{K}_t, \mathbf{k}_t)$；
3. 用**真实非线性动力学**做 Forward Pass（带步长回溯 line search $\alpha \in (0, 1]$）：$\mathbf{a}_t = \hat{\mathbf{a}}_t + \mathbf{K}_t(\mathbf{s}_t - \hat{\mathbf{s}}_t) + \alpha \mathbf{k}_t$，更新名义轨迹并迭代至收敛。

（注：如果连动力学 $f$ 本身也展开到二阶 Hessian 张量，就是 **DDP（Differential Dynamic Programming）**；而 iLQR 只展开动力学到一阶，相当于 Gauss-Newton 近似，计算快得多且更容易保持 $\mathbf{Q}_{\mathbf{a}\mathbf{a},t}$ 正定。）

## Policy Learning with Models: Pathwise Backprop vs. Policy Gradients

在线规划每次决策都要现场跑优化，部署延迟大；更通用的做法是用学出来的模型在后台训练一个闭环神经网络策略 $\pi_\theta(\mathbf{a}_t \mid \mathbf{s}_t)$。

既然神经网络动力学模型 $f_\phi(\mathbf{s}_t, \mathbf{a}_t)$ 本身完全可微，第一反应当然是把策略和模型串成一个巨型计算图，直接用自动微分做 **Backprop Through Time（Pathwise Gradient）** 对闭环回报 $J(\theta) = \sum_{t=1}^H r(\mathbf{s}_t, \mathbf{a}_t)$ 求导！按链式法则展开（`lec-16.pdf` Slide 17 & `section-8.pdf` Eq. 3）：

$$\nabla_\theta J(\theta) = \sum_{t=1}^{H} \frac{d\mathbf{a}_t}{d\theta}\,\frac{d\mathbf{s}_{t+1}}{d\mathbf{a}_t} \left( \sum_{t'=t+1}^{H} \frac{dr_{t'}}{d\mathbf{s}_{t'}} \left( \prod_{t''=t+2}^{t'} \left( \frac{d\mathbf{s}_{t''}}{d\mathbf{a}_{t''-1}}\frac{d\mathbf{a}_{t''-1}}{d\mathbf{s}_{t''-1}} + \frac{d\mathbf{s}_{t''}}{d\mathbf{s}_{t''-1}} \right) \right) \right)$$

盯着最里层那个连乘号 $\prod_{t''=t+2}^{t'}$ 看三秒，警铃就该大作了——这和训练超深 RNN 时一模一样，是一长串**雅可比矩阵的连乘**！

- 只要雅可比矩阵的特征值略大于 $1$ 或略小于 $1$，梯度就会随步长 $H$ 指数级**爆炸或消失**；
- 物理世界充满了混沌与接触突变（比如机械臂碰没碰到积木、双足机器人摔没摔倒），在混沌动力学里，哪怕初值只差 $10^{-6}$，几十步后轨迹就南辕北辙，Pathwise 梯度的方差反而比想象中大得多——这就是 Parmas et al. (2018) 所称的 **Curse of Chaos**！
- 相比之下，直接把模型当成黑盒仿真器，在里面跑 **Model-Free Policy Gradient** $\nabla_\theta J(\theta) \approx \frac{1}{N}\sum_{i,t} \nabla_\theta \log \pi_\theta(\mathbf{a}_{i,t}\mid \mathbf{s}_{i,t})\hat{Q}^\pi_{i,t}$，因为完全不乘雅可比矩阵，在模型里又能零成本并行采海量样本，往往比直接反传模型梯度稳定得多！

（注：当然，如果是用极短视界 $H$ 搭配学好的价值函数引导——比如 Dreamer 在隐空间里只想象 15 步然后接上 $V_\psi(\mathbf{s}_{t+15})$ 截断——Pathwise 梯度就能避开长程混沌爆炸，重新大放异彩。）

## The Curse of Long Rollouts: Dyna & MBPO

就算改用 Model-Free RL 在模型里训策略，还有一个无法回避的硬伤：**单步模型误差会随展开长度 $H$ 二次累积！**

这与 [[02_Behavioral_Cloning_Part1]] 里 Behavioral Cloning 的分布偏移完全同构：若模型每一步以 $\epsilon$ 的尺度偏离真实物理转移，一旦跑偏就进入模型从未见过的 OOD 状态，后续误差雪球般越滚越大，整条长轨迹的总误差高达 $\mathcal{O}(\epsilon H^2)$。

那直接把模型展开长度 $H$ 缩短（比如只跑 1~5 步）不就行了？看图就明白其中的两难：

![[assets/lec16/slide_20.png]]

- **左图（从 $\mathbf{s}_1$ 跑完整长 rollout）**：能看到整个回合的所有状态，但误差累积到完全失真；
- **中图（从 $\mathbf{s}_1$ 只跑短 rollout）**：误差小了，但策略永远见不到回合中后期的状态；
- **右图（从真实历史轨迹的中间状态分叉出短 rollout！）**：既把模型展开误差牢牢锁死在短步长内，又能覆盖整个任务全周期的多样状态！唯一代价是“分叉起点的状态分布来自旧数据（off-policy）”，但这对于 **Off-Policy RL（Q-Learning / SAC）** 来说根本不是问题！

这就是 Richard Sutton 早在 1990 年提出的经典框架 **Dyna**，以及现代深度强化学习中最成功的 Model-Based 算法家族——**MBA** (Gu et al., 2016)、**MVE** (Feinberg et al., 2018) 和 **MBPO (Model-Based Policy Optimization)** (Janner et al., 2019)——的核心思想！

把 **General Dyna / MBPO Recipe** 拆解出来极其优雅（`lec-16.pdf` Slides 23–24 & `section-8.pdf` Algorithm 5）：

1. 维护**两个经验池**：真实环境交互池 $\mathcal{B}_{\text{env}}$，以及模型生成数据池 $\mathcal{B}_{\text{model}}$；
2. 用当前策略在真实环境采数据存入 $\mathcal{B}_{\text{env}}$；
3. 在 $\mathcal{B}_{\text{env}}$ 上更新概率集成动力学模型 $\hat{p}_\phi(\mathbf{s}' \mid \mathbf{s}, \mathbf{a})$（及奖励模型 $\hat{r}_\phi$），**每次模型更新后清空或淘汰旧的 $\mathcal{B}_{\text{model}}$**；
4. 重复 $K$ 次短分支推演（branched rollouts）：
   - 从真实池采样起点 $\mathbf{s} \sim \mathcal{B}_{\text{env}}$；
   - 按当前策略 $\pi_\theta$ 选动作 $\mathbf{a} \sim \pi_\theta(\cdot \mid \mathbf{s})$（Dyna 也可以选池中动作或随机动作）；
   - 用模型推演 $k$ 步（往往 $k=1 \sim 5$ 就够了！）得到虚拟转移存入 $\mathcal{B}_{\text{model}}$；
5. 用任意标准 Off-Policy Model-Free 算法（如 SAC）在 $\mathcal{B}_{\text{env}} \cup \mathcal{B}_{\text{model}}$ 上做大量梯度更新（极高的 UTD ratio）！

反直觉的结论由此诞生：**现实中把动力学模型用得最猛的方式，往往不是拿它取代 Model-Free RL，而是把它当成一个“短程数据增强引擎”，去成倍加速 Off-Policy Model-Free 算法！** 在 MuJoCo 基准上，MBPO 的样本效率能比纯 SAC 高出一个数量级，最终渐近性能却与纯 Model-Free 持平。

## Latent State Space Models (World Models / PlaNet / Dreamer)

前面所有讨论都默认状态 $\mathbf{s}_t$ 是低维向量。但如果机器人只有摄像头像素 $\mathbf{o}_t$ 怎么办？直接建像素级转移模型 $p(\mathbf{o}_{t+1} \mid \mathbf{o}_t, \mathbf{a}_t)$ 既慢又充满无关细节（比如背景云朵飘动），而且单帧图像往往不满足马尔可夫性（看不出物体速度，属于 POMDP）。

破局之道是引入**低维隐马尔可夫状态 $\mathbf{s}_t$**（部分文献也记作 $\mathbf{z}_t$），构建由三块组成的 **Latent State Space Model（隐状态空间模型 / World Model）**：

- **Observation Model（观测/解码器）**：$p_\phi(\mathbf{o}_t \mid \mathbf{s}_t)$
- **Latent Dynamics Model（隐空间动力学）**：$p_\phi(\mathbf{s}_{t+1} \mid \mathbf{s}_t, \mathbf{a}_t)$
- **Reward Model（奖励模型）**：$p_\phi(r_t \mid \mathbf{s}_t, \mathbf{a}_t)$

![[assets/lec16/slide_31.png]]

如何联合训练这几个模块？和标准全观测模型的最大似然 $\max_\phi \sum_{i,t} \log p_\phi(\mathbf{s}_{t+1,i} \mid \mathbf{s}_{t,i}, \mathbf{a}_{t,i})$ 不同，这里 $\mathbf{s}_t$ 是看不见的隐变量，必须引入一个变分推断网络（Encoder）$q_\psi$ 来最大化序列数据的 **ELBO（变分下界）**：

$$\max_{\phi, \psi} \; \frac{1}{N} \sum_{i=1}^{N} \sum_{t=1}^{H} \mathbb{E}_{(\mathbf{s}_t, \mathbf{s}_{t+1}) \sim q_\psi}\!\left[\log p_\phi(\mathbf{s}_{t+1} \mid \mathbf{s}_t, \mathbf{a}_{t,i}) + \log p_\phi(\mathbf{o}_{t,i} \mid \mathbf{s}_t) + \log p_\phi(r_{t,i} \mid \mathbf{s}_t, \mathbf{a}_{t,i})\right] + \mathcal{H}(q_\psi)$$

（注：把 $\mathbb{E}_{q}[\log p(\mathbf{s}_{t+1}\mid \mathbf{s}_t, \mathbf{a}_t)] + \mathcal{H}(q)$ 合并，等价于每一步的重建项减去后验与动力学先验之间的 KL 散度 $-D_{\mathrm{KL}}\big(q_\psi(\mathbf{s}_{t+1} \mid \dots) \,\|\, p_\phi(\mathbf{s}_{t+1} \mid \mathbf{s}_t, \mathbf{a}_t)\big)$。）

这里 **Encoder $q_\psi$ 的设计**直接决定了模型上限：
1. **单步确定性编码器** $\mathbf{s}_t = g_\psi(\mathbf{o}_t)$：最简单，把 $\mathbf{s}_t$ 直接替换成 $g_\psi(\mathbf{o}_t)$ 即可端到端训练；但它有两个明显短板——单帧看不出速度和遮挡（无法处理 POMDP），且确定性编码器没有熵正则，隐空间容易塌缩成畸形流形；
2. **完整滤波/平滑后验（Filtering / Smoothing Posterior）**：如 $q_\psi(\mathbf{s}_t \mid \mathbf{o}_{1:t}, \mathbf{a}_{1:t-1})$（滤波）或 $q_\psi(\mathbf{s}_t, \mathbf{s}_{t+1} \mid \mathbf{o}_{1:H}, \mathbf{a}_{1:H})$（平滑），用 RNN/Transformer 聚合历史观测和动作。经典世界模型 **PlaNet / Dreamer** 采用的 **RSSM（Recurrent State-Space Model）** 正是将隐状态拆成确定性循环路径 $\mathbf{h}_t$（记住长程历史）和随机隐变量 $\mathbf{z}_t$（捕捉多模态未来不确定性）的精妙结合！

训好隐空间世界模型后，就可以在紧凑低维的 $\mathbf{s}_t$ 空间里为所欲为，完全甩开高维像素包袱：
- **Latent-Space MPC（如 PlaNet）**：用 Encoder 推断当前隐状态 $\mathbf{s}_t$，直接在低维隐动力学 $p_\phi(\mathbf{s}_{t+1}\mid \mathbf{s}_t, \mathbf{a}_t)$ 里跑 CEM 规划，执行第一步动作再重新编码；
- **Latent-Space Actor-Critic（如 SLAC & Dreamer）**：一方面，用学出来的表征 $\mathbf{s}_t \sim q_\psi$ 直接喂给 Q-function 和 Actor（SLAC，极大提升像素 RL 的表征质量）；另一方面，更进一步地直接在隐空间里用 $p_\phi$ 做短程“想象展开（latent imagination）”，把想象出的隐状态轨迹喂给 Actor-Critic 训练策略 $\pi_\theta(\mathbf{a}_t \mid \mathbf{s}_t)$（Dreamer），彻底不用解码回图像！

至此，只要还能和环境在线交互，我们已经手握 Model-Free 与 Model-Based 两大完整武器库。但如果在医疗、自动驾驶或大规模真实机器人场景里，**训练期间干脆不允许任何在线试错，只能啃一份固定的历史离线数据集**怎么办？下一讲 [[17_Offline_RL_Part1]] 正式揭开 **Offline RL** 的核心难题。
