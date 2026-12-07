---
title: "Lecture 19: Exploration"
course: "UC Berkeley CS 185/285: Deep Reinforcement Learning (Spring 2026)"
instructor: "Sergey Levine"
sources:
  - "Official Slides (Spring 2026): https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/slides/lec-19.pdf"
  - "Official Video (Spring 2026): https://www.youtube.com/watch?v=tHq2gcdtumQ"
tags:
  - cs285
  - reinforcement-learning
  - exploration
  - bandits
  - ucb
  - pseudo-counts
  - rnd
---

# Lecture 19: Exploration

Course Hub: [[00_CS285_Course_Overview]] · Prev: [[18_Offline_RL_Part2]] · Next: [[20_RL_Theory]]

前面十几讲里，只要任务有稠密奖励，无论是 PPO、DQN 还是 SAC 往往靠一点随机动作噪声（$\epsilon$-greedy 或高斯策略熵）就能把策略训出来。但一旦换到**稀疏奖励（sparse reward）**环境，情况立刻急转直下：Atari 里的 *Breakout* 随便晃两下挡板就能接到球拿分，标准 DQN 轻松通关；而 *Montezuma's Revenge* 里必须先爬下梯子、跳过移动的骷髅、再爬上左边的梯子拿到钥匙、原路返回打开大门才能拿到第一分——在这之前，哪怕被骷髅撞死也不会给任何负奖励。

为什么人类看一眼屏幕就知道要躲骷髅拿钥匙，而 RL 算法几乎寸步难行？因为人类天生带着对世界语义的先验知识，知道钥匙能开门、骷髅碰不得；对算法而言，这就像在玩纸牌游戏 **Mao**（规则手册里只有一句话：“唯一能告诉你的规则就是这一条”，其余所有规则全靠犯错被罚才摸索出来）。当任务需要很长的无奖励前置动作序列时，漫无目的的随机探索成功概率随步长呈指数衰减。

## The Exploration–Exploitation Dilemma & Tractability Spectrum

从形式上看，探索问题有两个看似不同的表述，实则一体两面：
1. **长程发现视角**：智能体如何发现那些需要一连串本身毫无奖励的复杂动作才能触发的高回报策略？
2. **权衡决策视角**：智能体如何在 **Exploitation**（继续执行当前已知回报最高的动作，比如去最喜欢的餐馆、投放转化率最高的广告、在已探明油田钻井）与 **Exploration**（尝试未知行为以期发现更高回报，比如试新餐馆、试新广告、去新地点勘探）之间做最优取舍？

我们能不能直接推导出一个数学上“最优”的探索算法？这取决于问题落在下面这条**理论可解性光谱（tractability spectrum）**的哪个位置：
- **Multi-armed bandits**（单步无状态 RL）$\to$ **Contextual bandits**（单步有状态 RL）$\to$ **Small tabular MDPs**：理论完全可处理，既可以写成贝叶斯模型识别（Bayesian model identification / POMDP）去精确计算信息价值，也能给出渐近最优的 Regret 上界；
- **Large MDPs with known low-rank features**：在强结构假设下仍有理论结果；
- **Large / continuous MDPs without special structure**（绝大多数深度 RL 场景）：精确最优探索在计算上完全不可行。实用路线是**从简单 Bandit/Tabular MDP 的最优理论里提取核心直觉，再用深度网络近似落地**。

## Multi-Armed Bandits: Regret, Optimism & Bayesian Perspectives

Multi-armed bandit（多臂老虎机）堪称探索领域的“果蝇”：没有状态转移，每步只需选一个动作 $a_t \in \{1, \dots, n\}$ 并观察随机奖励 $r(a_i) \sim p_{\theta_i}(r_i)$（例如伯努利分布 $p(r_i = 1) = \theta_i$），其中各臂真实参数 $\theta_i \sim p(\theta)$ 未知。

如果把未知的真实参数拼成一个不可观测的隐状态 $\mathbf{s} = [\theta_1, \dots, \theta_n]$，整个 Bandit 探索问题其实就是一个标准 **POMDP**，维护后验置信状态（belief state）$\hat{p}(\theta_1, \dots, \theta_n)$ 并求解该 POMDP 就能得到 **Bayes-optimal** 探索策略。但哪怕只是几个臂的简单 Bandit，连续高维的 belief state 空间就已经大到算不动了，杀鸡焉用牛刀——用简单得多的启发式准则同样能拿到极强的理论保证。

衡量探索算法好坏的标准指标是累计 **Regret（遗憾值）**——前 $H$ 步里，始终选真实最优臂的期望总回报与算法实际所得回报之差：

$$\mathrm{Reg}(H) = H\,\mathbb{E}\!\left[r(a^\star)\right] - \sum_{t=1}^{H} r(a_t)$$

（注：一个好算法的平均每步遗憾 $\mathrm{Reg}(H)/H$ 必须随 $H \to \infty$ 趋于 $0$，也就是次线性遗憾 sublinear regret；如果是纯随机或死守次优臂，遗憾会呈线性 $O(H)$ 爆炸。）

### 1. Optimism in the Face of Uncertainty (UCB)

最经典且最容易往深度 RL 迁移的准则叫**面对不确定性保持乐观（Optimism in the Face of Uncertainty）**。对每个动作维护历史平均回报 $\hat{\mu}_a$ 和不确定性/方差估计 $\sigma_a$：
- 纯利用（exploitation）：选 $a = \arg\max_a \hat{\mu}_a$；
- 乐观估计（optimistic estimate）：选 $a = \arg\max_a \big(\hat{\mu}_a + C\,\sigma_a\big)$。

直觉一句话就能说清：**先把每个看起来“还有潜力”的臂都试一遍，直到你非常确定它不行，才放弃它。** Auer 等人的经典 **UCB（Upper Confidence Bound）** 算法直接用动作访问次数 $N(a)$ 构造置信上界：

$$a = \arg\max_a \left[\hat{\mu}_a + \sqrt{\frac{2\ln H}{N(a)}}\right]$$

只要某个臂被选的次数 $N(a)$ 够少，它的乐观加分项就大到迫使算法去试它；随着 $N(a)$ 增大，置信区间收窄，算法自然收敛到真正最优的臂。UCB 的累计遗憾满足 $\mathrm{Reg}(H) = O(\log H)$，在信息论意义上已经达到任何 Bandit 算法所能达到的最优阶。

### 2. Posterior Sampling (Thompson Sampling) & Information Gain

除了乐观主义，Bandit 文献里还有两条同样深刻的主线（也在深度 RL 探索中衍生出对应方法）：
- **Thompson Sampling（后验采样）**：维护参数后验分布 $\hat{p}(\theta_1, \dots, \theta_n)$；每轮从后验中采一组假设参数 $\tilde{\theta} \sim \hat{p}(\theta)$，假装这组参数就是真的，直接选 $a = \arg\max_a \mathbb{E}[r(a)\mid \tilde{\theta}]$。它把探索自然地嵌入到概率采样里——某个臂只要在后验里还有机会成为最优，就会按对应概率被抽中。
- **Information Gain（信息增益）**：显式选择能最大程度降低未知参数后验不确定性的动作，即最大化观测结果与未知模型参数之间的互信息 $\mathcal{I}(r(a); \theta \mid \mathcal{D}) = \mathcal{H}(\hat{p}(\theta)) - \mathbb{E}_{r}[\mathcal{H}(\hat{p}(\theta \mid r))]$（后续会在贝叶斯动力学探索与第 23 讲的信息论探索中进一步展开）。

## Scaling Optimism to Deep RL: Exploration Bonuses & Pseudo-Counts

要把 UCB 的直觉搬进一般 MDP，最简洁的做法是把置信上界变成一个**探索奖励加成（exploration bonus）** $\mathcal{B}(N(\mathbf{s}))$（或 $\mathcal{B}(N(\mathbf{s}, \mathbf{a}))$），只要它是关于访问次数单调递减的函数即可：

$$r^+(\mathbf{s}, \mathbf{a}) = r(\mathbf{s}, \mathbf{a}) + \mathcal{B}(N(\mathbf{s}))$$

然后把 $r^+$ 直接替换原始奖励 $r$，塞进**任何**无模型 RL 算法（DQN、PPO、SAC）里照常训练！这种即插即用的设计非常优雅，唯一工程代价是需要调好 bonus 的权重系数（太大则智能体沉迷“看风景”不干正事，太小则退回盲目探索）。文献中常见的几种计数加成形式包括：

| Method | Exploration Bonus $\mathcal{B}(N(\mathbf{s}))$ | Notes |
| :--- | :---: | :--- |
| **UCB** | $\sqrt{\dfrac{2\ln n}{N(\mathbf{s})}}$ | 直接源自多臂老虎机置信上界（$n$ 为总步数） |
| **MBIE-EB** (Strehl & Littman, 2008) | $\sqrt{\dfrac{1}{N(\mathbf{s})}}$ | Bellemare et al. (2016) 在 Atari 上实际采用的经典形式 |
| **BEB** (Kolter & Ng, 2009) | $\dfrac{1}{N(\mathbf{s})}$ | 贝叶斯探索加成，衰减更快 |

但放到图像像素或连续机器人状态空间里，立刻撞上一堵墙：**我们几乎永远不会两次遇到完全一模一样的状态，几乎所有状态的精确计数 $N(\mathbf{s})$ 永远是 $0$ 或 $1$！** 可直觉上，状态之间是有相似度的——机械手刚举起锤子偏了 1 毫米，虽然像素不一样，但它显然和上一帧“很熟”，而第一次把钉子砸进木板才是真正的新状态。

### Pseudo-Counts via Density Models (Bellemare et al., 2016)

为了在连续/高维状态间泛化计数，Bellemare 等人提出了一个极其巧妙的**伪计数（Pseudo-Count）**推导：对迄今为止见过的所有状态 $\mathcal{D}$ 拟合一个概率密度模型 $p_\theta(\mathbf{s})$。当我们新走一步观察到 $\mathbf{s}_i$ 后，把 $\mathbf{s}_i$ 加入数据集得到 $\mathcal{D} \cup \{\mathbf{s}_i\}$，再做一步更新得到新的密度模型 $p_{\theta'}(\mathbf{s})$（即“记录密度” recoding probability）。

如果这个密度模型表现得像一个理想的直方图计数器，那么在总步数为 $\hat{n}$、状态 $\mathbf{s}_i$ 出现过 $\hat{N}(\mathbf{s}_i)$ 次时，加入一次 $\mathbf{s}_i$ 前后的概率应当满足联立方程：

$$p_\theta(\mathbf{s}_i) = \frac{\hat{N}(\mathbf{s}_i)}{\hat{n}}, \qquad p_{\theta'}(\mathbf{s}_i) = \frac{\hat{N}(\mathbf{s}_i) + 1}{\hat{n} + 1}$$

两个方程、两个未知数（$\hat{N}(\mathbf{s}_i)$ 和 $\hat{n}$），直接解出来就是伪计数闭式解：

$$\hat{n} = \frac{1 - p_{\theta'}(\mathbf{s}_i)}{p_{\theta'}(\mathbf{s}_i) - p_\theta(\mathbf{s}_i)}\, p_\theta(\mathbf{s}_i), \qquad \hat{N}(\mathbf{s}_i) = \hat{n}\, p_\theta(\mathbf{s}_i) = \frac{p_\theta(\mathbf{s}_i)\big(1 - p_{\theta'}(\mathbf{s}_i)\big)}{p_{\theta'}(\mathbf{s}_i) - p_\theta(\mathbf{s}_i)}$$

直觉非常漂亮：如果把 $\mathbf{s}_i$ 塞进去训一步后，模型对 $\mathbf{s}_i$ 的概率估计猛涨了一大截（$p_{\theta'} - p_\theta$ 很大），说明模型以前没见过类似状态，于是分母大、伪计数 $\hat{N}(\mathbf{s}_i)$ 很小、探索加成极高；反之如果概率几乎纹丝不动，说明这是老熟人，伪计数很大、加成趋近于零。

![[assets/lec19/slide_18.png]]

（注：选什么生成模型来做 $p_\theta(\mathbf{s})$ 很讲究——我们需要它能**直接输出标量概率密度**，但根本不需要它生成高清逼真的图像，这和 GAN 等主流生成模型的诉求恰好相反！Bellemare 等人当年在 Atari 上用的是轻量的 **CTS（Context Tree Switching）** 像素自回归模型，每个像素条件依赖于左上角邻域；加上 $1/\sqrt{\hat{N}(\mathbf{s})}$ 加成后，原本在 *Montezuma's Revenge* 上拿 0 分的 DQN 一举突破到 3000+ 分，探索房间数大幅扩张。其他常见替代包括 PixelCNN、压缩长度、以及判别式密度估计 EX2。）

## Heuristic Novelty via Prediction Error & Random Network Distillation (RND)

再往深想一层：既然我们根本不需要高质量生成样本，甚至都不需要多么精准的概率密度估计——**我们真正想要的只是判断一个状态“新不新”！**

由此诞生了一大类极简的**误差驱动新颖度估计（heuristic estimation of counts via errors）**：假设存在某个固定的目标函数 $f^\star(\mathbf{s}, \mathbf{a})$，我们拿经验池 $\mathcal{D} = \{(\mathbf{s}_i, \mathbf{a}_i)\}$ 去监督拟合一个预测网络 $\hat{f}_\theta(\mathbf{s}, \mathbf{a})$，并直接把预测误差当探索加成：

$$\mathcal{E}(\mathbf{s}, \mathbf{a}) = \left\|\hat{f}_\theta(\mathbf{s}, \mathbf{a}) - f^\star(\mathbf{s}, \mathbf{a})\right\|_2^2$$

在见过很多次的数据点附近，$\hat{f}_\theta$ 已经把 $f^\star$ 贴合得严丝合缝（low novelty，误差小）；而在未探索区域，拟合网络在泛化边界外与目标函数偏离很大（high novelty，误差大）。

关键问题在于：**目标函数 $f^\star$ 应该选什么？**
1. **前向动力学预测（Next-State Prediction）**：令 $f^\star(\mathbf{s}, \mathbf{a}) = \mathbf{s}'$（或其隐空间特征，如 ICM / Curiosity-driven Exploration）。凡是物理规律还没摸透的地方，下一帧预测误差就大，智能体就会主动去探索。
2. **Random Network Distillation（RND，Burda et al., 2018）**：直接把 $f^\star$ 设为一个**随机初始化且全程冻结权重**的神经网络 $f_\phi(\mathbf{s})$（或 $f_\phi(\mathbf{s}, \mathbf{a})$），让可训练网络 $\hat{f}_\theta$ 拼命去蒸馏拟合这个随机网络的输出：

$$\mathcal{E}_{\mathrm{RND}}(\mathbf{s}) = \left\|\hat{f}_\theta(\mathbf{s}) - f_\phi(\mathbf{s})\right\|_2^2$$

![[assets/lec19/slide_23.png]]

乍听起来“让一个网络去学另一个随机网络的输出”荒唐透顶，但细想却是神来之笔：随机网络本身是一个**确定性（deterministic）且足够复杂的非线性函数**，只有在真实访问过的状态流形上，$\hat{f}_\theta$ 才能把它拟合准确；一旦踏入新区域，预测误差立刻飙升。RND 实现起来只有十几行代码，却在 *Montezuma's Revenge* 上首次超越了人类平均水平。

## Practical Deep RL Extensions & Intrinsic Motivation Pitfalls

把上面的 Bandit 理论和深度探索技巧放到一起看，工程落地时还有两个必须牢记的延伸与深坑：

### 1. Deep Exploration via Ensembles (Bootstrapped DQN)

单纯给单步奖励加 bonus 虽然简单，但它是“短视的”——策略必须先靠偶发探索撞到高 bonus 状态，再经过无数次 Bellman Backup 才能把远方的新颖度传回起点。而 **Bootstrapped DQN**（Osband et al., 2016）和 **Ensemble Disagreement** 把 Thompson Sampling 搬到了深度 RL 中：
- 同时维护 $K$ 个独立初始化（并用不同 bootstrap 掩码训练）的 $Q$-网络头 $\{Q_{\theta_1}, \dots, Q_{\theta_K}\}$；
- 在整个 **episode 开始时随机抽一个头 $k \sim \mathrm{Uniform}(1, \dots, K)$**，整局都坚定地按 $\arg\max_{\mathbf{a}} Q_{\theta_k}(\mathbf{s}, \mathbf{a})$ 行动。

在已探索区域，所有头拟合的是相同的数据，彼此一致；在未知区域，不同头因为初始化差异产生分歧（epistemic uncertainty），锁定同一个头执行一整局就能产生**时间上连贯的深度探索（temporally extended / deep exploration）**，而不是每步原地抖动。如果把集成的预测方差直接当作探索加成，就又回到了乐观主义的 UCB 家族。

### 2. The Noisy TV Problem (Aleatoric vs. Epistemic Uncertainty)

基于预测误差的内在动机（intrinsic motivation）有一个著名的致命陷阱——**Noisy TV Problem（雪花电视机问题）**：
假设迷宫墙上挂着一台电视，智能体只要按一下遥控器，屏幕就会随机切到一帧全新生成的白噪声雪花图。如果你用的是**动力学预测误差** $\|\hat{f}_\theta(\mathbf{s}, \mathbf{a}) - \mathbf{s}'\|^2$ 当探索加成，那么下一帧白噪声在数学上**永远不可预测**（这是环境固有的 **aleatoric uncertainty**，而不是模型知识欠缺导致的 **epistemic uncertainty**）。结果智能体会彻底上瘾，一辈子站在电视机前疯狂按遥控器刷无穷无尽的探索加成，再也不去走迷宫！

RND 之所以比朴素前向动力学预测抗造得多，核心就在于它的目标 $f_\phi(\mathbf{s})$ 是关于当前状态的**确定性函数**——即便环境转移本身是随机的（比如扔骰子），只要结果落在有限的状态集合里，$\hat{f}_\theta$ 很快就能记住每个结果对应的 $f_\phi(\mathbf{s})$，误差迅速归零，不会被转移随机性骗住。（注：但如果电视机屏幕本身每次都生成高维连续的新随机白噪声图像、导致输入 $\mathbf{s}$ 本身永不重复，RND 依然会吃瘪——此时仍需要把探索目标约束到“可控状态”或任务相关的表征空间，这也是第 23 讲无监督技能发现与互信息探索要解决的更深问题。）

搞清了探索为什么难以及如何在深度 RL 里近似乐观主义之后，下一讲 [[20_RL_Theory]] 我们暂且把探索用“神谕采样器”剥离出去，用严格的数学工具拆解 RL 理论的根基：Bellman 算子压缩性、Simulation Lemma、样本复杂度，以及函数近似误差是如何随步长疯狂滚雪球的。
