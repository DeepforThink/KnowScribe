---
title: "Lecture 13: Control as Variational Inference, MaxEnt RL & Inverse RL"
course: "UC Berkeley CS 185/285: Deep Reinforcement Learning (Spring 2026)"
instructor: "Sergey Levine"
sources:
  - "Official Slides (Spring 2026): https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/slides/lec-13.pdf"
  - "Official Video (Spring 2026): https://www.youtube.com/watch?v=H4jYNHZy8GQ"
  - "Official Discussion Section 7 (Spring 2026): https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/sections/section-7.pdf"
tags:
  - cs285
  - control-as-inference
  - maxent-rl
  - sac
  - inverse-rl
  - gail
---

# Lecture 13: Control as Variational Inference, MaxEnt RL & Inverse RL

Course Hub: [[00_CS285_Course_Overview]] · Prev: [[12_Variational_Inference_in_RL]] · Next: [[14_LLM_RL]]

上一讲我们在概率图模型里挂上二值最优性变量 $\mathcal{O}_t$，用精确消息传递漂亮地推出了软值迭代与玻尔兹曼策略，却在随机动力学环境下撞上了一个棘手的 bug——$\log \mathbb{E}[\exp(V_{t+1}(\mathbf{s}_{t+1}))]$。这一讲先把这个**乐观偏差（Optimism Problem）**彻底挖透，并用 [[11_Variational_Inference]] 的变分推断将其一举根治，直接导出整个**最大熵强化学习（Maximum Entropy RL）**理论与当今最核心的 off-policy 连续控制算法 **Soft Actor-Critic (SAC)**；后半场再把这套图模型倒过来用，推导**逆强化学习（MaxEnt IRL / Guided Cost Learning）**以及它与 **GAN / GAIL** 的深刻等价性。

## The Optimism Problem in Stochastic Dynamics

回顾上一讲精确后向消息传递取对数后的 Q 函数递推式：

$$Q_t(\mathbf{s}_t, \mathbf{a}_t) = r(\mathbf{s}_t, \mathbf{a}_t) + \log \mathbb{E}_{\mathbf{s}_{t+1} \sim p(\cdot \mid \mathbf{s}_t, \mathbf{a}_t)}\!\left[\exp\!\big(V_{t+1}(\mathbf{s}_{t+1})\big)\right]$$

当环境动力学是随机的时候，由 Jensen 不等式（$\exp$ 严格凸），一定有：

$$\log \mathbb{E}_{\mathbf{s}_{t+1}}\!\left[\exp\!\big(V_{t+1}(\mathbf{s}_{t+1})\big)\right] \;\ge\; \mathbb{E}_{\mathbf{s}_{t+1}}\!\left[V_{t+1}(\mathbf{s}_{t+1})\right]$$

而且当某个低概率状态具有极高价值时，指数函数会把它不成比例地放大，使整个期望向**最幸运的那个结果**严重倾斜——这就是所谓的**乐观偏差（Optimism Bias）**。

为什么精确概率推断会犯这种“买彩票当稳赚”的错误？拆开联合后验 $p(\mathbf{s}_{1:T}, \mathbf{a}_{1:T} \mid \mathcal{O}_{1:T})$ 一看就全明白了：
- 对动作求条件分布 $p(\mathbf{a}_t \mid \mathbf{s}_t, \mathcal{O}_{1:T})$，问的是“给定我拿到了高回报，我的动作分布长啥样？”——**这是我们想要的策略**；
- 但同时，条件于 $\mathcal{O}_{1:T}$ 也悄悄改变了状态转移分布：$p(\mathbf{s}_{t+1} \mid \mathbf{s}_t, \mathbf{a}_t, \mathcal{O}_{1:T}) \neq p(\mathbf{s}_{t+1} \mid \mathbf{s}_t, \mathbf{a}_t)$！它问的是“给定我拿到了高回报，大自然的骰子长啥样？”——答案自然是“骰子全朝对我最有利的一面落”！

也就是说，精确推断把“环境动力学”也当成了可以听从智能体指挥的自由变量：智能体会故意选择高风险的赌博动作，因为它天真地以为只要条件于 $\mathcal{O}_{1:T}=1$，物理规律就会配合自己掷出大吉。

## Fixing Optimism via Variational Inference: Deriving MaxEnt RL

真正该问的问题是：**“给定高回报目标，且保持环境物理动力学 $p(\mathbf{s}_{t+1} \mid \mathbf{s}_t, \mathbf{a}_t)$ 绝对不被篡改，最优的动作策略应该是什么？”**

把这个问题翻译成 [[11_Variational_Inference]] 的语言，简直严丝合缝！令观测变量 $\mathbf{x} = \mathcal{O}_{1:T}$，隐变量 $\mathbf{z} = (\mathbf{s}_{1:T}, \mathbf{a}_{1:T})$，我们不想直接用会篡改动力学的真实后验 $p(\mathbf{s}_{1:T}, \mathbf{a}_{1:T} \mid \mathcal{O}_{1:T})$，而是构造一个**显式锁死物理动力学和初始状态分布**的变分分布族 $q(\mathbf{s}_{1:T}, \mathbf{a}_{1:T})$：

$$q(\mathbf{s}_{1:T}, \mathbf{a}_{1:T}) = p(\mathbf{s}_1) \prod_{t=1}^{T} p(\mathbf{s}_{t+1} \mid \mathbf{s}_t, \mathbf{a}_t)\, q(\mathbf{a}_t \mid \mathbf{s}_t)$$

在这张新的变分图模型里，唯一可以自由优化的只有策略 $q(\mathbf{a}_t \mid \mathbf{s}_t)$，物理转移 $p(\mathbf{s}_{t+1} \mid \mathbf{s}_t, \mathbf{a}_t)$ 和初始分布 $p(\mathbf{s}_1)$ 与真实世界完全一致。

![[assets/lec13/slide_09.png]]

现在直接套用 ELBO 公式 $\log p(\mathbf{x}) \ge \mathbb{E}_{\mathbf{z} \sim q(\mathbf{z})}[\log p(\mathbf{x}, \mathbf{z}) - \log q(\mathbf{z})]$，把联合概率展开（假定均匀动作先验，常数项略去）：

$$\begin{aligned}
\log p(\mathcal{O}_{1:T})
&\ge \mathbb{E}_{(\mathbf{s}_{1:T}, \mathbf{a}_{1:T}) \sim q}\!\left[\log p(\mathcal{O}_{1:T}, \mathbf{s}_{1:T}, \mathbf{a}_{1:T}) - \log q(\mathbf{s}_{1:T}, \mathbf{a}_{1:T})\right] \\
&= \mathbb{E}_{(\mathbf{s}_{1:T}, \mathbf{a}_{1:T}) \sim q}\!\Bigg[\cancel{\log p(\mathbf{s}_1)} + \sum_{t=1}^T \cancel{\log p(\mathbf{s}_{t+1} \mid \mathbf{s}_t, \mathbf{a}_t)} + \sum_{t=1}^T \log p(\mathcal{O}_t \mid \mathbf{s}_t, \mathbf{a}_t) \\
&\qquad\qquad\qquad\qquad - \cancel{\log p(\mathbf{s}_1)} - \sum_{t=1}^T \cancel{\log p(\mathbf{s}_{t+1} \mid \mathbf{s}_t, \mathbf{a}_t)} - \sum_{t=1}^T \log q(\mathbf{a}_t \mid \mathbf{s}_t)\Bigg] \\
&= \mathbb{E}_{(\mathbf{s}_{1:T}, \mathbf{a}_{1:T}) \sim q}\!\left[\sum_{t=1}^T \big(r(\mathbf{s}_t, \mathbf{a}_t) - \log q(\mathbf{a}_t \mid \mathbf{s}_t)\big)\right] \\
&= \sum_{t=1}^T \mathbb{E}_{(\mathbf{s}_t, \mathbf{a}_t) \sim q}\!\left[r(\mathbf{s}_t, \mathbf{a}_t) + \mathcal{H}\!\big(q(\cdot \mid \mathbf{s}_t)\big)\right]
\end{aligned}$$

所有未知的环境动力学项全部精确消掉！而最后剩下来的变分下界（把 $q(\mathbf{a}_t \mid \mathbf{s}_t)$ 改写成熟悉的策略符号 $\pi(\mathbf{a}_t \mid \mathbf{s}_t)$），恰好就是著名的**最大熵强化学习（Maximum Entropy RL）目标**：

$$J_{\mathrm{MaxEnt}}(\pi) = \sum_{t=1}^T \mathbb{E}_{(\mathbf{s}_t, \mathbf{a}_t) \sim \pi}\!\left[r(\mathbf{s}_t, \mathbf{a}_t) + \mathcal{H}\!\big(\pi(\cdot \mid \mathbf{s}_t)\big)\right]$$

换句话说：**最小化轨迹分布 $q(\tau)$ 与最优后验 $p(\tau \mid \mathcal{O}_{1:T})$ 之间的反向 KL 散度，在动力学锁死的约束下，严格等价于同时最大化期望累积奖励与每一步策略的熵！**

### Variational Backward Pass (Soft Value Iteration)

如果我们用动态规划从 $t = T$ 倒推直接求解这个变分目标（最大化最后一步开始逐层往前优化 $q(\mathbf{a}_t \mid \mathbf{s}_t)$），会得到什么递推式？

以任意一步 $t$ 为例，给定未来的最优软价值 $V_{t+1}(\mathbf{s}_{t+1})$，当前步要最大化的是：

$$\max_{q(\cdot \mid \mathbf{s}_t)} \; \mathbb{E}_{\mathbf{a}_t \sim q(\cdot \mid \mathbf{s}_t)}\!\Big[\underbrace{r(\mathbf{s}_t, \mathbf{a}_t) + \mathbb{E}_{\mathbf{s}_{t+1} \sim p(\cdot \mid \mathbf{s}_t, \mathbf{a}_t)}\!\big[V_{t+1}(\mathbf{s}_{t+1})\big]}_{Q_t(\mathbf{s}_t, \mathbf{a}_t)}\Big] + \mathcal{H}\!\big(q(\cdot \mid \mathbf{s}_t)\big)$$

注意这正是 $-D_{\mathrm{KL}}\!\big(q(\mathbf{a}_t \mid \mathbf{s}_t) \,\|\, \frac{\exp(Q_t(\mathbf{s}_t, \mathbf{a}_t))}{Z_t(\mathbf{s}_t)}\big) + \log Z_t(\mathbf{s}_t)$，其中 $Z_t(\mathbf{s}_t) = \int \exp(Q_t(\mathbf{s}_t, \mathbf{a}_t))\, d\mathbf{a}_t$！令 KL 散度归零即得闭式最优策略与软价值递推：

$$\begin{aligned}
Q_t(\mathbf{s}_t, \mathbf{a}_t) &= r(\mathbf{s}_t, \mathbf{a}_t) + \mathbb{E}_{\mathbf{s}_{t+1} \sim p(\cdot \mid \mathbf{s}_t, \mathbf{a}_t)}\!\left[V_{t+1}(\mathbf{s}_{t+1})\right] \\
V_t(\mathbf{s}_t) &= \log \int \exp\!\big(Q_t(\mathbf{s}_t, \mathbf{a}_t)\big)\, d\mathbf{a}_t = \operatorname{soft\,max}_{\mathbf{a}_t} Q_t(\mathbf{s}_t, \mathbf{a}_t) \\
\pi^\star(\mathbf{a}_t \mid \mathbf{s}_t) &= \exp\!\big(Q_t(\mathbf{s}_t, \mathbf{a}_t) - V_t(\mathbf{s}_t)\big)
\end{aligned}$$

对比上一讲的精确推断结果：那个讨厌的乐观项 $\log \mathbb{E}[\exp(V_{t+1})]$ 已经彻底变成了风险中性的普通期望 $\mathbb{E}[V_{t+1}]$！加入折扣因子 $\gamma$ 与显式温度系数 $\alpha$（控制奖励与熵的权衡：$r + \alpha \mathcal{H}(\pi)$）后，即为最一般的软贝尔曼方程（详细综述见 Levine, 2018）：

$$Q(\mathbf{s}, \mathbf{a}) = r(\mathbf{s}, \mathbf{a}) + \gamma\, \mathbb{E}_{\mathbf{s}'}\!\left[V(\mathbf{s}')\right], \qquad V(\mathbf{s}) = \alpha \log \int \exp\!\left(\frac{1}{\alpha} Q(\mathbf{s}, \mathbf{a})\right) d\mathbf{a}$$

（注：为什么实战中几乎一定要引入温度系数 $\alpha$ 或 $\beta$？因为不同任务的奖励量纲差好几个数量级——在奖励只有 $0.01$ 的环境里，固定 $\alpha=1$ 会让熵项完全淹没奖励，策略只会随机乱走；而在奖励动辄几千的环境里，$\alpha=1$ 又几乎没有探索效果。现代 SAC 甚至会自动调节 $\alpha$ 来维持一个预设的目标熵。）

## Maximum Entropy RL Algorithms: Soft Q-Learning, Soft PG & SAC

把这套软最优性方程塞进我们熟悉的三大 RL 算法家族，就长出了三个极具实战价值的算法：

### 1. Soft Q-Learning

只需把标准 Q-Learning / DQN 的目标值 $V(\mathbf{s}') = \max_{\mathbf{a}'} Q_{\bar{\theta}}(\mathbf{s}', \mathbf{a}')$ 替换成软最大值：

$$y_j = r(\mathbf{s}_j, \mathbf{a}_j) + \gamma\, \operatorname{soft\,max}_{\mathbf{a}_j'} Q_{\bar{\theta}}(\mathbf{s}_j', \mathbf{a}_j') = r(\mathbf{s}_j, \mathbf{a}_j) + \gamma \log \int \exp\!\big(Q_{\bar{\theta}}(\mathbf{s}_j', \mathbf{a}_j')\big)\, d\mathbf{a}_j'$$

并用目标网络 $Q_{\bar{\theta}}$ 最小化均方 Bellman 误差 $\sum_j (Q_\theta(\mathbf{s}_j, \mathbf{a}_j) - y_j)^2$。在离散动作空间里积分只是有限求和，直接算就行；但在连续动作空间里，算积分 $\int \exp(Q)\, d\mathbf{a}'$ 和从能量模型 $\pi(\mathbf{a}\mid\mathbf{s}) \propto \exp(Q)$ 采样都非常麻烦——这直接催生了下面的 Actor-Critic 版本。

### 2. Policy Gradient with Soft Optimality

把策略梯度目标直接换成最大熵 ELBO：

$$J(\theta) = \sum_{t=1}^T \mathbb{E}_{(\mathbf{s}_t, \mathbf{a}_t) \sim \pi_\theta}\!\left[r(\mathbf{s}_t, \mathbf{a}_t) + \alpha\, \mathcal{H}\!\big(\pi_\theta(\cdot \mid \mathbf{s}_t)\big)\right]$$

因为常见参数策略族（离散 Softmax、连续高斯）的熵都有闭式解析表达式，直接把 $\alpha \mathcal{H}(\pi_\theta(\cdot \mid \mathbf{s}_t))$ 当成正则项加到 PPO / A2C 的损失函数里就能防策略过早坍缩——事实上工程师们早就凭经验这么干了，Control as Variational Inference 给它补上了最坚实的概率论依据。

### 3. Soft Actor-Critic (SAC)

为了同时拥有 Q-Learning 的**极高 off-policy 样本效率**与显式策略网络的**连续动作易采样性**，把软最优性放进 Off-Policy Actor-Critic 框架，就得到了如今连续控制领域的绝对主力算法——**Soft Actor-Critic (SAC, Haarnoja et al., 2018)**。

![[assets/lec13/slide_16.png]]

SAC 维护一个经验回放池（Replay Buffer）$\mathcal{D}$、一个软 Q 网络 $\hat{Q}_\phi^\pi(\mathbf{s}, \mathbf{a})$（实战中用双 Q 网络 $\min(\hat{Q}_{\phi_1}, \hat{Q}_{\phi_2})$ 抑制高估，配目标网络 $\bar{\phi}$）和一个随机策略网络 $\pi_\theta(\mathbf{a} \mid \mathbf{s})$，每步循环如下：
1. **交互收集**：按当前策略执行一步 $\mathbf{a} \sim \pi_\theta(\cdot \mid \mathbf{s})$，将 $(\mathbf{s}, \mathbf{a}, r, \mathbf{s}')$ 存入 Replay Buffer $\mathcal{D}$；
2. **Critic 软 Bellman 目标**：从 $\mathcal{D}$ 采样 mini-batch $\{(\mathbf{s}_i, \mathbf{a}_i, r_i, \mathbf{s}_i')\}_{i=1}^B$。利用软状态价值恒等式 $V^\pi(\mathbf{s}') = \mathbb{E}_{\mathbf{a}' \sim \pi_\theta(\cdot \mid \mathbf{s}')}[\hat{Q}_\phi^\pi(\mathbf{s}', \mathbf{a}')] + \alpha \mathcal{H}(\pi_\theta(\cdot \mid \mathbf{s}')) = \mathbb{E}_{\mathbf{a}' \sim \pi_\theta(\cdot \mid \mathbf{s}')}[\hat{Q}_\phi^\pi(\mathbf{s}', \mathbf{a}') - \alpha \log \pi_\theta(\mathbf{a}' \mid \mathbf{s}')]$，单样本采样 $\mathbf{a}_i' \sim \pi_\theta(\cdot \mid \mathbf{s}_i')$ 构造目标：

$$y_i = r(\mathbf{s}_i, \mathbf{a}_i) + \gamma\,\Big(\hat{Q}_{\bar{\phi}}^\pi(\mathbf{s}_i', \mathbf{a}_i') - \alpha \log \pi_\theta(\mathbf{a}_i' \mid \mathbf{s}_i')\Big)$$

3. **更新 Critic $\phi$**：最小化均方误差 $\mathcal{L}_Q(\phi) = \frac{1}{B}\sum_{i=1}^B \big(\hat{Q}_\phi^\pi(\mathbf{s}_i, \mathbf{a}_i) - y_i\big)^2$；
4. **更新 Actor $\theta$**：最大化软期望回报与熵（等价于最小化 $D_{\mathrm{KL}}(\pi_\theta(\cdot \mid \mathbf{s}_i) \,\|\, \frac{\exp(\hat{Q}_\phi^\pi(\mathbf{s}_i, \cdot)/\alpha)}{Z})$）：

$$J_\pi(\theta) = \frac{1}{B}\sum_{i=1}^B \mathbb{E}_{\mathbf{a} \sim \pi_\theta(\cdot \mid \mathbf{s}_i)}\!\left[\hat{Q}_\phi^\pi(\mathbf{s}_i, \mathbf{a}) - \alpha \log \pi_\theta(\mathbf{a} \mid \mathbf{s}_i)\right]$$

关键一步在于怎么对 $J_\pi(\theta)$ 求梯度！这里直接祭出 [[11_Variational_Inference]] 的**重参数化技巧**：把连续动作写成 $\mathbf{a} = f_\theta(\epsilon; \mathbf{s}_i) = \tanh\!\big(\mu_\theta(\mathbf{s}_i) + \sigma_\theta(\mathbf{s}_i) \odot \epsilon\big)$（$\epsilon \sim \mathcal{N}(0, \mathbf{I})$），梯度直接穿过可微的 Critic 网络 $\hat{Q}_\phi^\pi$ 回传给 $\theta$，方差极低且能充分复用 Replay Buffer 中的所有历史状态 $\mathbf{s}_i$！

（注：为什么 SAC 在连续控制里广受欢迎？它同时集齐了四大优势：① 完全 off-policy，样本效率极高；② 最大熵目标天然驱动多模态探索并提升鲁棒性；③ 重参数化策略梯度方差远小于 REINFORCE；④ 避免了 DDPG/TD3 确定性策略容易陷入局部次优或对探索噪声超参敏感的问题。）

## Inverse Reinforcement Learning (MaxEnt IRL)

前面我们一直假设奖励函数 $r(\mathbf{s}, \mathbf{a})$ 是老天爷给好的。但现实中——比如让机器人往杯子里倒水、在城市道路上像老司机一样平稳驾驶——**写一个既不遗漏细节又不被钻空子的奖励函数，往往比跑 RL 本身还难**。

普通模仿学习（Behavioral Cloning）只是机械复制专家的动作，不理解专家行动背后的意图，一旦换了环境动力学或稍微偏离轨迹就容易崩；而人类模仿他人时，学的是**背后的意图（即奖励函数）**，哪怕自己身体结构不同、需要采用完全不同的动作也能完成任务。

这就是**逆强化学习（Inverse Reinforcement Learning, IRL）**：给定由专家策略 $\pi^\star$ 采集的示范轨迹 $\{\tau_i\}_{i=1}^N$，反推出能解释这些示范的奖励函数 $r_\psi(\mathbf{s}, \mathbf{a})$。

单看这个问题其实是**欠定的（underspecified）**——比如恒为零的奖励 $r(\mathbf{s}, \mathbf{a}) \equiv 0$ 可以让任何策略都成为最优策略！而 **Control as Inference** 概率图模型立刻提供了最优雅的解决方案（MaxEnt IRL, Ziebart et al., 2008）：假设专家服从软最优分布 $p(\mathcal{O}_t \mid \mathbf{s}_t, \mathbf{a}_t, \psi) = \exp(r_\psi(\mathbf{s}_t, \mathbf{a}_t))$，于是示范轨迹的似然为：

$$p(\tau \mid \mathcal{O}_{1:T}, \psi) = \frac{1}{Z(\psi)}\, p(\tau) \exp\!\big(r_\psi(\tau)\big), \qquad r_\psi(\tau) \triangleq \sum_{t=1}^T r_\psi(\mathbf{s}_t, \mathbf{a}_t)$$

其中 $Z(\psi) = \int p(\tau) \exp(r_\psi(\tau))\, d\tau$ 是对所有可能轨迹积分的**配分函数（Partition Function）**。对专家示范做最大似然估计（丢掉不依赖 $\psi$ 的 $\log p(\tau_i)$）：

$$\mathcal{L}(\psi) = \frac{1}{N}\sum_{i=1}^N \log p(\tau_i \mid \mathcal{O}_{1:T}, \psi) = \frac{1}{N}\sum_{i=1}^N r_\psi(\tau_i) - \log Z(\psi) + \text{const}$$

### Exact Gradient of the Partition Function

难点全在算不出来的 $\log Z(\psi)$ 上——但我们对 $\psi$ 求梯度看看会发生什么奇迹！

$$\begin{aligned}
\nabla_\psi \mathcal{L}(\psi)
&= \frac{1}{N}\sum_{i=1}^N \nabla_\psi r_\psi(\tau_i) - \frac{1}{Z(\psi)} \nabla_\psi \int p(\tau) \exp\!\big(r_\psi(\tau)\big)\, d\tau \\
&= \frac{1}{N}\sum_{i=1}^N \nabla_\psi r_\psi(\tau_i) - \int \underbrace{\frac{1}{Z(\psi)} p(\tau) \exp\!\big(r_\psi(\tau)\big)}_{p(\tau \mid \mathcal{O}_{1:T}, \psi)} \nabla_\psi r_\psi(\tau)\, d\tau \\
&= \mathbb{E}_{\tau \sim \pi^\star}\!\left[\nabla_\psi r_\psi(\tau)\right] - \mathbb{E}_{\tau \sim p(\tau \mid \mathcal{O}_{1:T}, \psi)}\!\left[\nabla_\psi r_\psi(\tau)\right]
\end{aligned}$$

公式的物理意义直白得惊人：**第一项拉高专家示范轨迹的奖励，第二项压低当前奖励 $r_\psi$ 所诱导出的软最优策略跑出来的轨迹的奖励！** 直到当前奖励诱导出的软最优行为与专家示范在期望上无法区分，梯度归零。

### Guided Cost Learning (Importance-Sampled IRL)

朴素做法要求每更新**一步**奖励参数 $\psi$，都在内循环把 MaxEnt RL 跑至完全收敛以得到精确的 $p(\tau \mid \mathcal{O}_{1:T}, \psi)$——这在深度 RL 里贵得完全无法接受。

**Guided Cost Learning (GCL, Finn et al., ICML 2016)** 的做法是：不要每次都重头训到收敛，而是维护一个当前策略 $\pi$，每轮只做少量步更新，并用**重要性采样（Importance Sampling）**修正分布偏差！计算未归一化权重 $w_j = \frac{p(\tau_j)\exp(r_\psi(\tau_j))}{\pi(\tau_j)}$（配分函数 $Z(\psi)$ 会在自归一化分母 $\sum_j w_j$ 中自动消去）：

$$w_j = \frac{\cancel{p(\mathbf{s}_1)} \prod_t \cancel{p(\mathbf{s}_{t+1} \mid \mathbf{s}_t, \mathbf{a}_t)} \exp\!\big(r_\psi(\mathbf{s}_t, \mathbf{a}_t)\big)}{\cancel{p(\mathbf{s}_1)} \prod_t \cancel{p(\mathbf{s}_{t+1} \mid \mathbf{s}_t, \mathbf{a}_t)}\, \pi(\mathbf{a}_t \mid \mathbf{s}_t)} = \frac{\exp\!\big(r_\psi(\tau_j)\big)}{\prod_t \pi(\mathbf{a}_t \mid \mathbf{s}_t)}$$

未知的环境转移动力学再次完美消去！于是得到高效的交替更新梯度：

$$\nabla_\psi \mathcal{L}(\psi) \approx \frac{1}{N}\sum_{i=1}^N \nabla_\psi r_\psi(\tau_i) - \frac{1}{\sum_{j=1}^M w_j} \sum_{j=1}^M w_j \nabla_\psi r_\psi(\tau_j)$$

![[assets/lec13/slide_27.png]]

## Adversarial Imitation Learning: IRL as a GAN & GAIL

盯着上面 GCL 的交替循环看两秒：策略 $\pi$ 拼命提高奖励让自己更像专家，奖励 $r_\psi$ 拼命拉高专家轨迹得分、压低策略轨迹得分——**这不活脱脱就是一个 GAN（Generative Adversarial Network）吗？**

Finn & Christiano 等人（2016）证明了两者之间精确的数学等价性。在标准 GAN 中，区分真实分布 $p^\star(\tau)$ 与生成分布 $p_\theta(\tau)$ 的最优判别器满足 $D^\star(\tau) = \frac{p^\star(\tau)}{p_\theta(\tau) + p^\star(\tau)}$。把 MaxEnt IRL 的能量模型 $p^\star(\tau) = \frac{1}{Z} p(\tau) \exp(r_\psi(\tau))$ 代入，动力学项 $p(\tau)$ 再次分子分母全部消去，得到**结构化判别器**：

$$D_\psi(\tau) = \frac{p(\tau)\frac{1}{Z}\exp\!\big(r_\psi(\tau)\big)}{p(\tau)\prod_t \pi_\theta(\mathbf{a}_t \mid \mathbf{s}_t) + p(\tau)\frac{1}{Z}\exp\!\big(r_\psi(\tau)\big)} = \frac{\frac{1}{Z}\exp\!\big(r_\psi(\tau)\big)}{\prod_t \pi_\theta(\mathbf{a}_t \mid \mathbf{s}_t) + \frac{1}{Z}\exp\!\big(r_\psi(\tau)\big)}$$

用标准的二分类交叉熵同时优化奖励参数 $\psi$ 与标量估计 $Z$：

$$\max_{\psi, Z}\; \mathbb{E}_{\tau \sim p^\star}\!\left[\log D_\psi(\tau)\right] + \mathbb{E}_{\tau \sim \pi_\theta}\!\left[\log\big(1 - D_\psi(\tau)\big)\right]$$

高方差的重要性权重 $w_j$ 彻底消失（被吸收进了 $Z$ 中），同时在收敛时我们不仅得到了模仿策略 $\pi_\theta$，还显式恢复出了可迁移的奖励函数 $r_\psi$。

更进一步，如果干脆放弃这种特殊参数化，直接用一个普通的二分类神经网络 $D_\psi(\mathbf{s}, \mathbf{a})$ 区分专家样本和策略样本，并用 $\log D_\psi$（或 $-\log(1 - D_\psi)$）作为奖励去更新策略，就是著名的 **GAIL（Generative Adversarial Imitation Learning, Ho & Ermon, 2016）**：
- **优点**：实现极简，少了很多需要微调的部件，在模仿任务上通常收敛更稳；
- **缺点**：训练收敛时策略分布与专家完全重合，普通判别器在所有地方都输出 $D_\psi \equiv 0.5$——**它在收敛后“什么都不知道”**，没法把学到的“奖励”拿去新环境里重新优化策略。

到此为止，我们已经把从变分推断到控制推断、MaxEnt RL 再到奖励学习（IRL）的整条理论链条彻底打通。下一讲 [[14_LLM_RL]] 我们迎来 Spring 2026 最具时代感的重头戏：**把这套策略梯度、KL 约束与偏好奖励学习直接搬到大语言模型（LLM）上——推导 RLHF、GRPO、DPO 以及序列部分可观测决策。**
