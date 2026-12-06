---
title: "Lecture 4: Reinforcement Learning Basics (MDPs, Value Functions & Algorithm Taxonomy)"
course: "UC Berkeley CS 185/285: Deep Reinforcement Learning"
instructor: "Sergey Levine"
sources:
  - "Official Slides (Spring 2026): https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/slides/lec-4.pdf"
  - "Official Video (Spring 2026): https://www.youtube.com/watch?v=FcpIul7rAEE"
tags:
  - cs285
  - reinforcement-learning
  - mdp
  - value-function
  - q-function
---

# Lecture 4: Reinforcement Learning Basics

Course Hub: [[00_CS285_Course_Overview]] · Prev: [[03_Behavioral_Cloning_Part2]] · Next: [[05_Policy_Gradients]]

如果手里没有好的专家示范，或者希望机器能超越示范者，我们就不能只问“专家在这个状态下会干嘛”，而要定义一个可量化的好坏标准——奖励函数 $r(\mathbf{s}, \mathbf{a})$，让智能体自己去最大化长期累积回报。这一讲先把整个强化学习的形式化语言、通用算法骨架以及各类算法之间的核心权衡一次性立起来。

## Markov Decision Processes (MDPs)

从最简单的概率动力学模型 **Markov Chain** 开始：$\mathcal{M} = \{\mathcal{S}, \mathcal{T}\}$，其中 $\mathcal{S}$ 是状态空间，$\mathcal{T}$ 是状态转移算子 $\mathcal{T}(\mathbf{s}_{t+1}, \mathbf{s}_t) = p(\mathbf{s}_{t+1} \mid \mathbf{s}_t)$。如果把时刻 $t$ 的状态分布写成向量 $\mu_t$，那么下一时刻的状态分布就是一次简单的矩阵乘法：

$$\mu_{t+1} = \mathcal{T}\mu_t \quad\Longleftrightarrow\quad p_{t+1}(\mathbf{s}') = \sum_{\mathbf{s} \in \mathcal{S}} \mathcal{T}(\mathbf{s}', \mathbf{s})\, p_t(\mathbf{s})$$

加入智能体的动作与奖励，就得到 **Markov Decision Process (MDP)**：$\mathcal{M} = \{\mathcal{S}, \mathcal{A}, \mathcal{T}, r\}$。此时转移概率同时依赖当前状态和动作 $p(\mathbf{s}_{t+1} \mid \mathbf{s}_t, \mathbf{a}_t)$，因此 $\mathcal{T}$ 不再是二维矩阵，而是一个三维张量 $\mathcal{T}_{i,j,k} = p(\mathbf{s}_{t+1}=i \mid \mathbf{s}_t=j, \mathbf{a}_t=k)$：

$$p_{t+1}(\mathbf{s}') = \sum_{\mathbf{s}, \mathbf{a}} \mathcal{T}(\mathbf{s}', \mathbf{s}, \mathbf{a})\, p_t(\mathbf{s})\, p_t(\mathbf{a} \mid \mathbf{s})$$

如果智能体看不到完整状态 $\mathbf{s}_t$、只能看到传感器观测 $\mathbf{o}_t$，那就再引入观测空间 $\mathcal{O}$ 和发射概率 $\mathcal{E}(\mathbf{o}_t \mid \mathbf{s}_t)$，升级为 **POMDP** $\mathcal{M} = \{\mathcal{S}, \mathcal{A}, \mathcal{O}, \mathcal{T}, \mathcal{E}, r\}$。后续几讲为了推导清晰，大多先在 MDP 设定下展开（但像下一讲的 Policy Gradients 其实天然兼容 POMDP）。

一个很有用的视角转换是：**一旦固定了策略 $\pi_\theta(\mathbf{a}_t \mid \mathbf{s}_t)$，一个 MDP 立刻退化成了一个增广状态空间 $(\mathbf{s}_t, \mathbf{a}_t)$ 上的普通 Markov Chain！** 它的状态-动作转移概率为：

$$p_{\pi_\theta}\big((\mathbf{s}_{t+1}, \mathbf{a}_{t+1}) \mid (\mathbf{s}_t, \mathbf{a}_t)\big) = p(\mathbf{s}_{t+1} \mid \mathbf{s}_t, \mathbf{a}_t)\, \pi_\theta(\mathbf{a}_{t+1} \mid \mathbf{s}_{t+1})$$

把轨迹简记为 $\tau = (\mathbf{s}_1, \mathbf{a}_1, \dots, \mathbf{s}_H, \mathbf{a}_H)$，由马尔可夫性可以立即因式分解出整条轨迹的联合分布（trajectory distribution）：

$$p_\theta(\tau) = p(\mathbf{s}_1) \prod_{t=1}^{H} \pi_\theta(\mathbf{a}_t \mid \mathbf{s}_t)\, p(\mathbf{s}_{t+1} \mid \mathbf{s}_t, \mathbf{a}_t)$$

## The Objective of RL: Finite vs. Infinite Horizon

强化学习要优化的不是眼前的单步奖励（Sergey 课上打了个比方：开车时如果只看当前不撞人，等你快撞上行人的那一秒已经彻底来不及刹车了），而是整段轨迹的期望总回报：

$$\theta^\star = \arg\max_\theta \; \mathbb{E}_{\tau \sim p_\theta(\tau)}\!\left[\sum_{t=1}^{H} r(\mathbf{s}_t, \mathbf{a}_t)\right]$$

利用期望的线性性，可以把这个对整条轨迹的期望等价拆成每一步状态-动作边缘分布（state-action marginal）$p_\theta(\mathbf{s}_t, \mathbf{a}_t)$ 的求和：

$$\theta^\star = \arg\max_\theta \; \sum_{t=1}^{H} \mathbb{E}_{(\mathbf{s}_t, \mathbf{a}_t) \sim p_\theta(\mathbf{s}_t, \mathbf{a}_t)}\!\left[r(\mathbf{s}_t, \mathbf{a}_t)\right]$$

（注：这里有一个 RL 文献里常见的记号省略——对不同的时间步 $t$，$p_\theta(\mathbf{s}_t, \mathbf{a}_t)$ 其实并不是同一个分布，只是为了省事没在 $p_\theta$ 上再标下标 $t$，读公式时需要自己意会。）

为什么要多此一举写成边缘分布求和？因为当步长趋于无穷（$H \to \infty$）时，轨迹空间 $\tau$ 变成无穷维、累积和也可能发散；但如果把目标改成平均每步回报 $\lim_{H\to\infty}\frac{1}{H}\sum_{t=1}^H \mathbb{E}_{p_\theta(\mathbf{s}_t,\mathbf{a}_t)}[r(\mathbf{s}_t,\mathbf{a}_t)]$，在满足一定正则条件（遍历性）时，增广马尔可夫链的边缘分布会收敛到一个**平稳分布（stationary distribution）** $\bar{\mu}$：

$$\bar{\mu} = \mathcal{T}_\theta \bar{\mu} \quad\Longrightarrow\quad (\mathcal{T}_\theta - \mathbf{I})\bar{\mu} = 0$$

也就是说，$\bar{\mu}$ 正是转移算子 $\mathcal{T}_\theta$ 对应特征值为 $1$ 的特征向量，无限步长目标瞬间化简成了一个干净的内积 $\bar{\mu}^\top \vec{r}$。实战中我们通常不会真的去解这个特征向量方程，但这个线性代数视角在后面分析算法收敛性和分布偏移时极其好用。

（另外，Sergey 顺带点破了一个常见误解：哪怕环境转移和策略全是确定性的，RL 目标里依然写着期望 $\mathbb{E}$，因为期望本身是关于策略参数 $\theta$ 的**光滑函数**——即使单个事件非黑即白、奖励函数不可微，加了随机性和期望之后，我们就能对它求导了。）

## Anatomy of an RL Algorithm

几乎所有强化学习算法，剥掉花哨的外衣之后，都共享同一个三步循环骨架：

![[assets/lec04/slide_18.png]]

1. **Generate samples（橙色框）**：把策略放到环境里跑，收集交互轨迹（Sergey 课上特别补了一句：这里**未必总是用当前最优策略去采样**，后面讲探索 Exploration 时会故意多样化采样，去收集更有信息量的样本）；
2. **Fit a model / estimate the return（绿色框）**：评估当前策略的表现——最简单就是直接把轨迹奖励加起来（如 REINFORCE），复杂一点就是拟合价值函数 $V/Q$，或者直接拟合环境物理动力学模型 $f_\phi(\mathbf{s}_t, \mathbf{a}_t) \to \mathbf{s}_{t+1}$；
3. **Improve the policy（蓝色框）**：根据绿色框的评估结果更新策略。

不同算法之间真正的差别，在于**哪一步最耗时间/最贵**。在纯仿真器里（比如 MuJoCo / 游戏），橙色框采样本几乎不要钱，大头在绿色/蓝色框的神经网络训练；而在真实物理机器人上，橙色框每采一条数据都要真机跑半天甚至有摔坏风险，因此必须极力压榨绿色框把每条数据的价值榨干。

## Value Functions and Q-Functions

回到目标函数 $J(\theta) = \sum_{t=1}^H \mathbb{E}_{(\mathbf{s}_t,\mathbf{a}_t) \sim p_\theta(\mathbf{s}_t,\mathbf{a}_t)}[r(\mathbf{s}_t,\mathbf{a}_t)]$，把嵌套期望从第 1 步展开：

$$J(\theta) = \mathbb{E}_{\mathbf{s}_1 \sim p(\mathbf{s}_1)}\!\left[\,\mathbb{E}_{\mathbf{a}_1 \sim \pi(\mathbf{a}_1 \mid \mathbf{s}_1)}\!\left[r(\mathbf{s}_1, \mathbf{a}_1) + \mathbb{E}_{\mathbf{s}_2 \sim p(\cdot\mid \mathbf{s}_1,\mathbf{a}_1)}\!\left[\,\mathbb{E}_{\mathbf{a}_2 \sim \pi(\cdot\mid \mathbf{s}_2)}[r(\mathbf{s}_2,\mathbf{a}_2) + \dots]\right]\right]\right]$$

观察中括号里从任意时刻 $t$ 往后的未来期望总回报，我们就自然得到了 RL 里最核心的两个定义：

**Q-Function（状态-动作价值函数）**：在状态 $\mathbf{s}_t$ 强行采取动作 $\mathbf{a}_t$，之后一直按策略 $\pi$ 走，能拿到的期望总回报：

$$Q^\pi(\mathbf{s}_t, \mathbf{a}_t) = \sum_{t'=t}^{H} \mathbb{E}_{\pi_\theta}\!\left[r(\mathbf{s}_{t'}, \mathbf{a}_{t'}) \mid \mathbf{s}_t, \mathbf{a}_t\right]$$

**Value Function（状态价值函数）**：在状态 $\mathbf{s}_t$ 下直接按策略 $\pi$ 行动能拿到的期望总回报，即 $Q^\pi$ 关于当前策略动作的期望：

$$V^\pi(\mathbf{s}_t) = \mathbb{E}_{\mathbf{a}_t \sim \pi(\mathbf{a}_t \mid \mathbf{s}_t)}\!\left[Q^\pi(\mathbf{s}_t, \mathbf{a}_t)\right]$$

（注：同样要留意有限步长 $H$ 下的记号习惯——$Q^\pi(\mathbf{s}_t, \mathbf{a}_t)$ 其实隐式依赖剩余步数 $H-t$，对不同的 $t$ 不是同一个函数，只是常规记号省略了下标 $t$。）

于是整门课的优化目标可以极度紧凑地写成 $J(\theta) = \mathbb{E}_{\mathbf{s}_1 \sim p(\mathbf{s}_1)}[V^\pi(\mathbf{s}_1)]$，而且 $Q^\pi$ 和 $V^\pi$ 之间满足一步递推关系（Bellman 期望方程的基础）：

$$Q^\pi(\mathbf{s}_t, \mathbf{a}_t) = r(\mathbf{s}_t, \mathbf{a}_t) + \mathbb{E}_{\mathbf{s}_{t+1} \sim p(\cdot \mid \mathbf{s}_t, \mathbf{a}_t)}\!\left[V^\pi(\mathbf{s}_{t+1})\right]$$

为什么 $Q$ 和 $V$ 如此好用？因为**只要手里有了 $Q^\pi$，改进策略立刻变得一目了然**：
- **贪心改写（Value-based 思路）**：在状态 $\mathbf{s}$ 下，直接选能让 $Q^\pi(\mathbf{s}, \mathbf{a})$ 最大的那个动作 $\mathbf{a}^\star = \arg\max_{\mathbf{a}} Q^\pi(\mathbf{s}, \mathbf{a})$，新策略一定不会比原来的 $\pi$ 更差；
- **梯度微调（Policy Gradient / Actor-Critic 思路）**：既然 $V^\pi(\mathbf{s})$ 是当前策略动作的平均得分，那么只要某个动作满足 $Q^\pi(\mathbf{s}, \mathbf{a}) > V^\pi(\mathbf{s})$（即比平均水平好），就提高选它的概率，否则降低它的概率。

## Taxonomy of RL Algorithms & Key Trade-offs

对照前面的三步解剖图，整个 RL 大家族可以按“绿色框算什么、蓝色框怎么改策略”清清楚楚地分成四大流派：

| Family | Green Box (Evaluation / Model) | Blue Box (Policy Improvement) | Typical Examples |
| :--- | :--- | :--- | :--- |
| **Policy Gradients** | 直接累加采样轨迹回报 | 直接对 $J(\theta)$ 做梯度上升 | REINFORCE, PPO, TRPO |
| **Value-Based** | 拟合**最优策略**的价值函数 $Q^\star(\mathbf{s},\mathbf{a})$ | 无显式策略网络，直接取 $\arg\max_{\mathbf{a}} Q(\mathbf{s},\mathbf{a})$ | Q-Learning, DQN |
| **Actor-Critic** | 拟合**当前策略**的价值函数 $V^\pi$ 或 $Q^\pi$ | 用 Critic 提供的优势信号更新 Actor 策略梯度 | A2C, SAC, TD3 |
| **Model-Based** | 拟合环境动力学模型 $p_\phi(\mathbf{s}_{t+1}\mid \mathbf{s}_t,\mathbf{a}_t)$ | 用模型直接规划（MPC），或通过模型反传梯度更新策略，或用模型造假数据喂给无模型算法 | MPC, Dyna, Dreamer |

既然流派这么多，为什么不能只学“最好”的那一种？Sergey 课上专门花了一整节讲清了选型时的三个硬性权衡：

### 1. Sample Efficiency vs. Wall-Clock Time

样本效率（需要多少条环境交互数据才能训出好策略）的核心分水岭是 **Off-policy vs. On-policy**：
- **On-policy**（如纯 Policy Gradient）：策略参数只要更新了一步，旧数据分布就过时了，必须全部扔掉重采，所以最费样本；
- **Off-policy**（如 Q-Learning、Model-Based RL）：哪怕策略变了，依然可以反复复用历史经验池里的旧数据，样本效率高几个数量级。

![[assets/lec04/slide_36.png]]

但这里有个新手极易掉进去的思维陷阱：**Sample Efficiency 高 $\neq$ 训练时间（Wall-Clock Time）短！**
如果仿真器极快（每秒能跑上百万步），On-policy 算法虽然要几千万步样本，但因为每次更新计算极其简单，可能十几分钟就跑完了；反过来，Model-Based 或复杂的 Off-policy 算法虽然只要几万步样本，但每一步都要做大量规划或梯度迭代，在快仿真器里反而跑得更慢。只有在真机机器人或极慢仿真器里，样本效率才是决定生死的指标。

### 2. Stability & Convergence

从监督学习转过来的人看到“算法到底收不收敛”往往会觉得奇怪——监督学习里只要沿着明确定义的 Loss 做梯度下降，至少保证能走到局部最优。

但 RL 里**很多最常用的算法根本不是在做梯度下降！**
- **Policy Gradient** 是少数真正沿着目标 $J(\theta)$ 做梯度上升的方法，因此收敛性相对可靠（代价是方差大、费样本）；
- **Value Function Fitting（如 Q-Learning）** 最小化的是 Bellman 误差（拟合误差），而不是直接最大化任务回报，结合深度神经网络和 off-policy 采样后，在最坏情况下**没有任何理论收敛保证**，很容易训崩或发散；
- **Model-Based RL** 拟合的是环境转移误差，模型准不准和策略好不好之间隔着一层，而且规划时极易被策略钻模型误差的空子（model exploitation）。

### 3. Implicit Assumptions

选算法时还要看任务本身满不满足它的隐含假设：Value-based 方法通常最依赖**全可观测（Full Observability）**；纯 Policy Gradient 和不少 Model-based 方法依赖 **Episodic Learning**（任务有明确的起止回合）；而直接通过模型反传梯度的方法则要求动力学与奖励具备**连续性与光滑性**。

理清了这张全景地图，下一讲 [[05_Policy_Gradients]] 我们就从最直接、理论最干净的一条线切入——直接对目标函数 $J(\theta)$ 求导，推导 REINFORCE 与一系列方差缩减技术。
