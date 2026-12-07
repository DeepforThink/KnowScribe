---
title: "Lecture 8: Q-Learning in Practice (DQN, Target Networks, Double Q, Multi-Step & Continuous Actions)"
course: "UC Berkeley CS 185/285: Deep Reinforcement Learning (Spring 2026)"
instructor: "Sergey Levine"
sources:
  - "Official Slides (Spring 2026): https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/slides/lec-8.pdf"
  - "Official Video (Spring 2026): https://www.youtube.com/watch?v=lQaVa53pS-Q"
  - "Official Discussion Section 4 (Spring 2026): https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/sections/section-4.pdf"
  - "Official Homework 3 (Spring 2026): https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/homeworks/hw3.pdf"
tags:
  - cs285
  - reinforcement-learning
  - dqn
  - double-q-learning
  - ddpg
  - sac
---

# Lecture 8: Q-Learning in Practice

Course Hub: [[00_CS285_Course_Overview]] · Prev: [[07_Value_Based_RL]] · Next: [[09_Off_Policy_Policy_Gradients]]

上一讲我们从理论上得到了极其优雅的 Online Q-Learning，但最后 Sergey 泼了一盆冷水：如果直接拿深度神经网络照着 Online Q-Learning 的三行公式写代码，几乎肯定会训崩。这一讲把深度 Q-Learning 从“纸面公式”变成“能打通 Atari 游戏和连续控制任务”的实战系统，逐一拆解 **Replay Buffer、Target Networks、Multi-Step Returns、Double Q-Learning**，以及连续动作空间下的 **NAF、DDPG、TD3 与 SAC**（也是 HW3 的核心实现内容）。

## Stabilizing Deep Q-Learning: Replay Buffer & Target Networks

朴素深度 Q-Learning 在实践中主要有两大直接崩坏源：

### 1. Correlated Sequential Samples $\to$ Experience Replay Buffer

在线交互时，相邻时间步的状态 $(\mathbf{s}_t, \mathbf{s}_{t+1}, \mathbf{s}_{t+2}, \dots)$ 高度相似（比如 Atari 游戏里连续几十帧画面几乎一样）。如果直接按时间顺序做 SGD，神经网络会严重过拟合当前局部场景、把刚学过的旧场景彻底忘光（catastrophic forgetting），梯度相关性极强且分布剧烈漂移。

**解法（Replay Buffer $\mathcal{R}$）**：把环境交互产生的每条转移 $(\mathbf{s}_t, \mathbf{a}_t, r_t, \mathbf{s}_{t+1}, d_t)$ 存进一个定长 FIFO 经验池 $\mathcal{R}$，每次训练从 $\mathcal{R}$ 中**均匀随机采样**一个 mini-batch 做梯度更新。这同时带来三个好处：
- 打破相邻样本之间的时间相关性，恢复近似 i.i.d. 的监督学习条件；
- 每条样本被反复复用多次，极大提升样本效率；
- 混合多个历史策略的数据，让训练数据分布更加平稳（stationary）。

（注：Replay Buffer 之所以对 Q-Learning 合法，完全归功于上一讲证明的 **Off-Policy** 性质；此外，必须随每条转移存储终止标志 `done` $d_t \in \{0, 1\}$，防止对回合终止态 $\mathbf{s}_{t+1}$ 错误自举！）

### 2. Moving Targets & Semi-Gradient $\to$ Target Networks

即便加了 Replay Buffer，朴素 Q-Learning 还有一个隐蔽的灾难——**Q-Learning 根本不是任何目标函数的梯度下降**！回头看更新式：

$$\theta \leftarrow \theta - \alpha\,\nabla_\theta Q_\theta(\mathbf{s}_i, \mathbf{a}_i)\Big(Q_\theta(\mathbf{s}_i, \mathbf{a}_i) - \underbrace{\big[r(\mathbf{s}_i, \mathbf{a}_i) + \gamma \max_{\mathbf{a}'} Q_\theta(\mathbf{s}_i', \mathbf{a}')\big]}_{y_i \text{ (no gradient!)}}\Big)$$

每做一步 SGD 更新 $\theta$，不仅左侧预测值 $Q_\theta(\mathbf{s}_i, \mathbf{a}_i)$ 变了，右侧回归目标 $y_i$ 也跟着一起跑（**Moving Target**），好比狗追自己的尾巴，很容易产生正反馈发散。反观 Fitted Q-Iteration 为什么稳定得多？因为在 FQI 的内层回归循环里，目标 $y_i$ 是**冻结不动**的，内层就是一个定义完备、保证收敛的普通监督回归！

**解法（Target Network $Q_{\bar{\theta}}$）**：单独维护一份滞后的目标网络参数 $\bar{\theta}$，专门用来计算 Bellman 目标（包含终止态掩码 $1-d_i$）：

$$y_i = r(\mathbf{s}_i, \mathbf{a}_i) + \gamma(1 - d_i)\max_{\mathbf{a}'} Q_{\bar{\theta}}(\mathbf{s}_i', \mathbf{a}')$$

$$\mathcal{L}(\theta) = \frac{1}{2B}\sum_{i=1}^{B} \big(Q_\theta(\mathbf{s}_i, \mathbf{a}_i) - y_i\big)^2$$

更新目标网络 $\bar{\theta}$ 有两种主流策略：
- **Hard Update（经典 DQN, Mnih et al. 2013/2015）**：保持 $\bar{\theta}$ 完全冻结，每隔 $N$ 步（例如 Atari 上 $N = 10{,}000$ 步）硬拷贝一次 $\bar{\theta} \leftarrow \theta$。优点是内层回归目标彻底固定、极稳；缺点是滞后极不均匀——刚拷贝完时滞后为 $0$，快拷贝前滞后高达 $10{,}000$ 步，拖慢价值传播；
- **Soft Update / Polyak Averaging（连续控制标配）**：每做一步梯度更新，就让 $\bar{\theta}$ 缓慢滑向 $\theta$，保证恒定的平滑滞后：
  $$\bar{\theta} \leftarrow \tau \theta + (1 - \tau)\bar{\theta} \qquad (\tau \approx 0.005,\ \text{Section 4 \& HW3 记号})$$
  （注：`lec-8.pdf` Slide 8 上把 $\tau$ 与 $1-\tau$ 对调写成了 $\bar{\theta} \leftarrow \tau \bar{\theta} + (1-\tau)\theta$ 且 $\tau=0.999$，数学上是完全等价的指数滑动平均 EMA，读论文和写代码时留意一下哪个系数小即可。）

### 3. The General 3-Process View & UTD Ratio

把 Replay Buffer 和 Target Network 抽象出来，所有价值迭代 / Q-Learning 家族其实都由三个异步或嵌套的进程组成：
- **Process 1（Data Collection）**：用探索策略（如 $\epsilon$-greedy）与环境交互，把新转移塞进 Replay Buffer，并淘汰过期旧数据；
- **Process 2（Target Update）**：把当前参数 $\theta$ 同步或平滑滑动到目标参数 $\bar{\theta}$；
- **Process 3（Q-Function Regression）**：从 Buffer 抽 mini-batch 拟合 $Q_\theta$ 去逼近 $Q_{\bar{\theta}}$ 算出的目标。

![[assets/lec08/slide_11.png]]

从这个统一视角看：Online Q-Learning 是三个进程同速且立即丢弃数据；经典 DQN 是 Process 1 和 Process 3 同速（每采 1 步做 $K=1$ 步梯度更新）、Process 2 很慢；FQI 则是 Process 3 嵌套在 Process 2 里面、再嵌套在 Process 1 里面。

每采集 $1$ 步环境数据所做的梯度更新步数 $K$，称为 **Update-to-Data (UTD) Ratio**。提高 UTD（比如 $K > 1$）能显著加速样本利用、提高样本效率，但代价是更多算力，且 UTD 过高会导致 Q 网络严重“过拟合”早期有限的 Buffer 数据并引发价值崩坏（这在后续 Offline RL 讲座里会深入剖析）。

## Multi-Step Returns in Q-Learning

硬更新 Target Network 带来一个直观副作用——**价值传播极慢（Slow Value Propagation）**。想象一条长度为 $L$ 的走廊，起点在 $S$，只有最右端有 $+1$ 奖励，初始 $Q_{\bar{\theta}} \equiv 0$。由于每 $N = 10{,}000$ 步才把 $\theta$ 拷给 $\bar{\theta}$，第 $1$ 轮只有倒数第 $1$ 格学会了 $+1$，第 $2$ 轮才传到倒数第 $2$ 格……把终点奖励传回起点足足需要 $L \times N$ 步！

解决办法是在 Q-Learning 里同样引入 **$n$-Step Return**，一次性把未来 $n$ 步真实奖励串起来再自举：

$$y_t^{(i)} = \sum_{t'=t}^{t+n-1} \gamma^{t'-t} r(\mathbf{s}_{t'}^{(i)}, \mathbf{a}_{t'}^{(i)}) + \gamma^n \max_{\mathbf{a}_{t+n}} Q_{\bar{\theta}}(\mathbf{s}_{t+n}^{(i)}, \mathbf{a}_{t+n})$$

优点立竿见影：训练前期 $Q$ 还是一团噪声时，用多步真实奖励既降低了自举偏差，又让奖励信号传播速度直接快了 $n$ 倍。

**但 $n$-Step Q-Learning 有一个严格的 Off-Policy Bias 隐患！**
单步目标只需要 $(\mathbf{s}_t, \mathbf{a}_t, r_t, \mathbf{s}_{t+1})$，所以完全 off-policy；而 $n$-step 目标把中间的 $n-1$ 个动作 $\mathbf{a}_{t+1}, \dots, \mathbf{a}_{t+n-1}$ 拿到的奖励直接加了进来——**这些动作是当年存入 Buffer 的旧探索策略采的，而不是当前贪心策略 $\arg\max Q$ 会选的动作！** 也就是说，严格意义上 $n$-step Q-Learning 不再是精确的 off-policy 算法。工程上通常有三种处理办法：
1. **直接忽略偏差，取很小的 $n$**（例如 Rainbow DQN 取 $n=3$，实验表明策略更新不算太快时，速度收益远大于微小的 off-policy 偏差）；
2. **动态截断（Cut the trace）**：一旦检测到轨迹中某一步 $\mathbf{a}_{t'}$ 不等于当前贪心动作，立刻在那里截断回退到自举（缺点是早期探索率高，常常退化成 $n=1$）；
3. **重要性采样修正**（如 Retrace($\lambda$) 算法）。

## Overestimation Bias & Double Q-Learning

用经典 DQN 跑 Atari 游戏，把网络预测的 $Q$ 值和智能体实际跑出来的真实折扣回报画在同一张图上，会发现一个触目惊心的现象（下图红线 vs. 红色水平线）：**DQN 预测的 Q 值长期系统性地大幅高于真实回报！**

![[assets/lec08/slide_16.png]]

根源在于 Bellman 目标里的 $\max$ 算子与函数逼近噪声的耦合。由 **Jensen 不等式**，对任意随机变量 $X_1, X_2$ 恒有：

$$\mathbb{E}\big[\max(X_1, X_2)\big] \ge \max\big(\mathbb{E}[X_1], \mathbb{E}[X_2]\big)$$

神经网络拟合出的 $Q_{\bar{\theta}}(\mathbf{s}', \mathbf{a}')$ 总带有随机估计误差（noise）。把 $\max_{\mathbf{a}'} Q_{\bar{\theta}}(\mathbf{s}', \mathbf{a}')$ 改写成两步：

$$\max_{\mathbf{a}'} Q_{\bar{\theta}}(\mathbf{s}', \mathbf{a}') = Q_{\bar{\theta}}\!\Big(\mathbf{s}',\; \arg\max_{\mathbf{a}'} Q_{\bar{\theta}}(\mathbf{s}', \mathbf{a}')\Big)$$

问题一目了然：**我们用同一个带噪声的网络 $Q_{\bar{\theta}}$，既负责“挑出最大动作”（$\arg\max$），又负责“给这个动作打分”（外层 $Q_{\bar{\theta}}$）！** 于是任何碰巧被正向噪声抬高的烂动作都会被 $\arg\max$ 精准挑中，再把偏高的值通过 Bellman 备份一层层传回前面的状态，越滚越大，甚至直接训爆。

**解法一：Double Q-Learning（van Hasselt, 2010）**
同时训练两套噪声去相关的独立网络 $Q_{\theta_A}$ 和 $Q_{\theta_B}$，交叉把“选动作”和“估值”解耦开：

$$\begin{aligned}
Q_{\theta_A}(\mathbf{s}, \mathbf{a}) &\leftarrow r + \gamma\, Q_{\theta_B}\!\Big(\mathbf{s}',\, \arg\max_{\mathbf{a}'} Q_{\theta_A}(\mathbf{s}', \mathbf{a}')\Big) \\
Q_{\theta_B}(\mathbf{s}, \mathbf{a}) &\leftarrow r + \gamma\, Q_{\theta_A}\!\Big(\mathbf{s}',\, \arg\max_{\mathbf{a}'} Q_{\theta_B}(\mathbf{s}', \mathbf{a}')\Big)
\end{aligned}$$

如果 $Q_{\theta_A}$ 对某个动作产生了正向噪声并选中了它，噪声独立的 $Q_{\theta_B}$ 不会跟着高估它，正向偏差就此消除。

**解法二：Double DQN（van Hasselt et al., 2016；HW3 Section 2.5）**
工程上连额外的网络都不用多建——DQN 手里本来就有在线网络 $Q_\theta$ 和目标网络 $Q_{\bar{\theta}}$！直接用**在线网络 $Q_\theta$ 选动作**，用**目标网络 $Q_{\bar{\theta}}$ 评估价值**：

$$y = r + \gamma(1 - d)\, Q_{\bar{\theta}}\!\Big(\mathbf{s}',\; \arg\max_{\mathbf{a}'} Q_\theta(\mathbf{s}', \mathbf{a}')\Big)$$

改动不到一行代码、零额外算力开销、几乎没有任何副作用，上图中蓝线（Double DQN）立刻把 Q 值拉回真实回报附近，且游戏得分大幅飙升。

**解法三：Clipped Double Q-Learning（TD3 / SAC；HW3 Section 3.6）**
当 $Q$ 函数搭配显式 Actor $\pi_\phi(\mathbf{a}\mid\mathbf{s})$ 使用时，动作已经由 Actor 给出，在线网络与目标网络差异太小，不足以消除高估。此时直接维护两个独立初始化的 Critic $Q_{\theta_1}, Q_{\theta_2}$（及各自目标网络 $Q_{\bar{\theta}_1}, Q_{\bar{\theta}_2}$），计算目标时直接取两者的**最小值**（悲观下界）：

$$y = r + \gamma(1 - d)\,\mathbb{E}_{\mathbf{a}' \sim \pi_\phi(\cdot \mid \mathbf{s}')}\!\left[\min_{i \in \{1, 2\}} Q_{\bar{\theta}_i}(\mathbf{s}', \mathbf{a}')\right]$$

（注：在 HW3 的 `Hopper-v4` 实验里，Single-Q 的 SAC 极易因 Q 值高估而训崩，而开启 Clipped Double-Q 后 Q 值稳健收敛、回报轻松突破 $1500$。此外，实战调优 DQN 还有几条黄金经验：Bellman 误差梯度可能极大，务必用 **Huber Loss** 或 **Gradient Clipping**；$\epsilon$ 探索率和学习率从高到低退火；Replay Buffer 尽量开大；不同随机种子方差很大，科研汇报必须跑多组 seed。）

## Q-Learning with Continuous Actions: NAF, DDPG, TD3 & SAC

DQN 在离散动作空间（如 Atari 的 4–18 个按键）大杀四方，因为网络只需一次前向输出长度为 $|\mathcal{A}|$ 的向量，就能瞬间算出 $\max_{\mathbf{a}'} Q(\mathbf{s}', \mathbf{a}')$。但换成连续动作空间（如多关节机械臂力矩 $\mathbf{a} \in \mathbb{R}^d$），**在每一步训练内循环里求解非线性全局最大化 $\max_{\mathbf{a}' \in \mathbb{R}^d} Q_\theta(\mathbf{s}', \mathbf{a}')$** 就成了死结。历史上演化出了三条经典路径：

### 1. Stochastic Optimization (Sample & Rank / CEM)

既然动作维度通常不高（$d \lesssim 40$），直接采样 $N$ 个候选动作 $\mathbf{a}_1, \dots, \mathbf{a}_N$ 并行前向求最大：$\max_{\mathbf{a}} Q(\mathbf{s}, \mathbf{a}) \approx \max\{Q(\mathbf{s}, \mathbf{a}_1), \dots, Q(\mathbf{s}, \mathbf{a}_N)\}$。想要更高精度，就用迭代随机优化 **Cross-Entropy Method (CEM)**（每轮挑出 top-$k$ 动作重新拟合高斯分布、再采样，重复几轮，如机械臂抓取名作 QT-Opt）。这种方法极其简单且高度并行，在 Offline RL 的测试时选动作里依然非常流行。

### 2. Easily Maximizable Function Classes: NAF

**Normalized Advantage Functions (NAF)**（Gu et al., 2016）把 $Q$ 网络强行参数化成关于动作 $\mathbf{a}$ 的负定二次型：

$$Q_\theta(\mathbf{s}, \mathbf{a}) = V_\theta(\mathbf{s}) - \frac{1}{2}\big(\mathbf{a} - \mu_\theta(\mathbf{s})\big)^\top P_\theta(\mathbf{s})\big(\mathbf{a} - \mu_\theta(\mathbf{s})\big), \qquad P_\theta(\mathbf{s}) = L_\theta(\mathbf{s}) L_\theta(\mathbf{s})^\top \succ 0$$

这样全局最大值解析可得：$\arg\max_{\mathbf{a}} Q_\theta(\mathbf{s}, \mathbf{a}) = \mu_\theta(\mathbf{s})$ 且 $\max_{\mathbf{a}} Q_\theta(\mathbf{s}, \mathbf{a}) = V_\theta(\mathbf{s})$。代价是表达能力受限——它强行假设 $Q(\mathbf{s}, \mathbf{a})$ 关于动作永远是单峰二次函数。

### 3. Learn an Approximate Maximizer: DDPG, TD3 & SAC

最通用也最成功的方法，是把“求 $\arg\max$”外包给第二个神经网络——一个专门学习逼近 $\arg\max_{\mathbf{a}} Q_\phi(\mathbf{s}, \mathbf{a})$ 的 Actor 网络！至此，**Q-Learning 与 Off-Policy Actor-Critic 殊途同归**。

**DDPG（Deep Deterministic Policy Gradient, Lillicrap et al., 2016）**：
训练一个确定性策略网络 $\mu_\theta(\mathbf{s}) \approx \arg\max_{\mathbf{a}} Q_\phi(\mathbf{s}, \mathbf{a})$，利用链式法则直接沿着 $Q_\phi$ 对动作的梯度上升：

$$\nabla_\theta Q_\phi\big(\mathbf{s}, \mu_\theta(\mathbf{s})\big) = \left.\frac{d \mu_\theta(\mathbf{s})}{d\theta}\frac{\partial Q_\phi(\mathbf{s}, \mathbf{a})}{\partial \mathbf{a}}\right|_{\mathbf{a}=\mu_\theta(\mathbf{s})}$$

Critic 目标使用目标网络 $Q_{\bar{\phi}}$ 和目标 Actor $\mu_{\bar{\theta}}$：$y_j = r_j + \gamma(1-d_j) Q_{\bar{\phi}}(\mathbf{s}_j', \mu_{\bar{\theta}}(\mathbf{s}_j'))$，两者均用 Polyak averaging 平滑更新（探索时在 $\mu_\theta(\mathbf{s})$ 上叠加高斯噪声）。

**TD3（Twin Delayed DDPG, Fujimoto et al., 2018）**：
给 DDPG 打上三块关键补丁解决过估计与训练抖动：（1）**Clipped Double-Q**（双 Critic 取 $\min$）；（2）**Target Policy Smoothing**（在目标动作 $\mu_{\bar{\theta}}(\mathbf{s}')$ 上加截断小噪声，防止 Actor 钻 $Q$ 函数尖峰误差的空子）；（3）**Delayed Policy Updates**（Critic 更新 2 次，Actor 和目标网络才更新 1 次）。

**SAC（Soft Actor-Critic, Haarnoja et al., 2018；Section 4 & HW3 核心）**：
把确定性 Actor 升级为带**最大熵正则（Maximum Entropy RL）**的随机策略，优化期望回报与策略熵之和：

$$J(\pi) = \sum_{t} \mathbb{E}_{(\mathbf{s}_t, \mathbf{a}_t) \sim \rho_\pi}\!\Big[r(\mathbf{s}_t, \mathbf{a}_t) + \alpha\,\mathcal{H}\big(\pi(\cdot \mid \mathbf{s}_t)\big)\Big], \qquad \mathcal{H}\big(\pi(\cdot \mid \mathbf{s})\big) = -\mathbb{E}_{\mathbf{a} \sim \pi(\cdot \mid \mathbf{s})}\big[\log \pi(\mathbf{a} \mid \mathbf{s})\big]$$

熵奖励既鼓励持续探索、防止策略过早塌缩为确定性策略，又能捕捉多模态可行解。SAC 完整由四大组件拼成（`section-4.pdf` & `hw3.pdf`）：
1. **Tanh-Squashed Reparameterized Gaussian Actor**：$\mathbf{a} = \tanh(\mu_\phi(\mathbf{s}) + \sigma_\phi(\mathbf{s}) \odot \epsilon),\ \epsilon \sim \mathcal{N}(0, \mathbf{I})$，将动作严格压缩在 $[-1, 1]$ 内并支持低方差路径反传；
2. **Clipped Double-Q Soft Critic Loss**（对 $i \in \{1, 2\}$ 分别最小化 $\mathbb{E}_{\mathcal{D}}[(Q_{\theta_i}(\mathbf{s}, \mathbf{a}) - y)^2]$）：
   $$y = r + \gamma(1 - d)\left(\min_{i \in \{1, 2\}} Q_{\bar{\theta}_i}(\mathbf{s}', \mathbf{a}') - \alpha \log \pi_\phi(\mathbf{a}' \mid \mathbf{s}')\right), \qquad \mathbf{a}' \sim \pi_\phi(\cdot \mid \mathbf{s}')$$
3. **Actor Loss**（固定 $\theta_i$，通过重参数化动作 $\mathbf{a} \sim \pi_\phi(\cdot \mid \mathbf{s})$ 最小化）：
   $$\mathcal{L}_\pi(\phi) = \mathbb{E}_{\mathbf{s} \sim \mathcal{D},\, \mathbf{a} \sim \pi_\phi(\cdot \mid \mathbf{s})}\!\left[\alpha \log \pi_\phi(\mathbf{a} \mid \mathbf{s}) - \min_{i \in \{1, 2\}} Q_{\theta_i}(\mathbf{s}, \mathbf{a})\right]$$
4. **Automatic Temperature Tuning（自动温度调节）**：把温度 $\alpha > 0$ 看作拉格朗日乘子（优化 $\log \alpha$ 保证正性），约束策略平均熵不低于目标熵 $\mathcal{H}_{\mathrm{tgt}}$（连续动作空间常取 $-\dim(\mathcal{A})$），通过双梯度下降最小化：
   $$\mathcal{L}(\alpha) = \mathbb{E}_{\mathbf{s} \sim \mathcal{D},\, \mathbf{a} \sim \pi_\phi(\cdot \mid \mathbf{s})}\!\Big[-\alpha\big(\log \pi_\phi(\mathbf{a} \mid \mathbf{s}) + \mathcal{H}_{\mathrm{tgt}}\big)\Big]$$

（注：HW3 提供了一个极妙的 debug 检验标准——在 `InvertedPendulum-v4` 上只开熵奖励、关掉 Q 优化时，1 维 tanh 压缩动作空间上的均匀分布最大熵恰好是 $\log 2 \approx 0.693$，如果日志里的熵远偏离这个值，一定是 `log_prob` 雅可比修正或熵实现写错了。）

## Back to Theory: Why These Tricks Matter

最后回到 Lecture 8 Part 5 的几何图景：上一讲我们证明了带函数逼近的 Bellman 迭代 $Q \leftarrow \Pi\mathcal{B} Q$ 复合了 $\ell_\infty$ 压缩 $\mathcal{B}$ 与 $\ell_2$ 投影 $\Pi$，**在任何范数下都不是压缩映射**——如图中右侧所示，把 $\mathcal{B} V$ 正交投影回神经网络函数流形 $\Omega$ 后，新点 $V'$ 反而可能离最优解 $V^\star$（黄星）更远！

![[assets/lec08/slide_33.png]]

这也从根源上解释了为什么 Q-Learning / SAC 比 Policy Gradient 更吃调参、在不同随机种子间波动更大：因为我们在没有严格收敛保证的算子上做迭代，**Replay Buffer**（让投影分布更平稳）、**Target Networks**（把移动目标钉住做成稳健内层回归）以及 **Double / Clipped Double Q**（掐断 $\max$ 正向噪声放大链），本质上都是把“不收敛风险”压制到工程可接受范围的护栏。

既然基于价值函数的方法始终带着“可能不收敛”的隐忧，有没有办法回到收敛性最稳健的 Policy Gradient 阵营，同时又把它的样本效率提上去、不再每更新一步就扔掉整批数据？下一讲 [[09_Off_Policy_Policy_Gradients]] 我们重返 Policy Gradients，用 **Importance Sampling** 打开多步复用数据的大门。
