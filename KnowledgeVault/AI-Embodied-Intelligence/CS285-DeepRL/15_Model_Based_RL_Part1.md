---
title: "Lecture 15: Model-Based RL (Part 1: Learned Simulators, Distributional Shift & Uncertainty)"
course: "UC Berkeley CS 185/285: Deep Reinforcement Learning (Spring 2026)"
instructor: "Sergey Levine"
sources:
  - "Official Slides (Spring 2026): https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/slides/lec-15.pdf"
  - "Official Video (Spring 2026): https://www.youtube.com/watch?v=WRdDOzVNN8I"
  - "Official Discussion Section 8 (Spring 2026): https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/sections/section-8.pdf"
tags:
  - cs285
  - reinforcement-learning
  - model-based-rl
  - uncertainty
  - bootstrap-ensembles
---

# Lecture 15: Model-Based RL (Part 1)

Course Hub: [[00_CS285_Course_Overview]] · Prev: [[14_LLM_RL]] · Next: [[16_Model_Based_RL_Part2]]

前面十几讲我们一直在**无模型（Model-Free）**世界里打转——不管是 Policy Gradients、Actor-Critic 还是 Q-Learning，算法对环境的物理规律一无所知，只能一遍遍拿策略去真实环境撞南墙。问题是在真机机器人、医疗或自动驾驶里，环境交互代价极高。一个极其自然的念头浮现出来：既然像 Sora、Veo 2 这样的生成式视频模型已经能逼真地“想象”物理世界了，我们能不能先用数据学出一个**环境动力学模型（learned simulator / world model）** $p_\phi(\mathbf{s}_{t+1} \mid \mathbf{s}_t, \mathbf{a}_t)$，然后关起门来在这个“脑内仿真器”里免费做规划或跑 RL？这一讲拆解这个直觉为什么在朴素实现下会彻底翻车，以及如何用**不确定性感知模型（Uncertainty-Aware Models）**稳住它。

## Can We Learn a "Simulator"? The Notional MBRL Algorithm

最朴素的 Model-Based RL（记为 **MBRL v0.5**，`section-8.pdf` Algorithm 1）只有三步，看起来像极了标准监督学习套壳 RL：

1. 用某个基础策略 $\pi_\beta(\mathbf{a} \mid \mathbf{s})$（例如随机策略或人类遥操作）在真实环境里采集转移数据集 $\mathcal{D} = \{(\mathbf{s}_i, \mathbf{a}_i, r_i, \mathbf{s}_i')\}_{i=1}^N$；
2. 用监督学习拟合一个确定性动力学模型 $f_\phi(\mathbf{s}, \mathbf{a}) \approx \mathbf{s}'$（若奖励函数未知，一并拟合 $\hat{r}_\phi(\mathbf{s}, \mathbf{a})$）：
   $$\phi^\star = \arg\min_\phi \sum_{i=1}^{N} \left\| f_\phi(\mathbf{s}_i, \mathbf{a}_i) - \mathbf{s}_i' \right\|_2^2$$
3. 把 $f_\phi$ 当成真实仿真器，在里面用任意规划/轨迹优化算法或 Model-Free RL（如 PPO、SAC）解出最优策略 $\pi_f$，最后直接部署到真实世界。

这个套路之所以诱人，是因为第 2 步是纯粹的**离线/异策略监督学习**——不管是谁采的数据、策略好坏与否，每一条 $(\mathbf{s}, \mathbf{a}, \mathbf{s}')$ 都包含同样扎实的物理规律信息（就算机器人摔了个狗吃屎，也能教会模型“这么甩胳膊会倒”），样本效率远高于 Model-Free RL。

但真把它搬到现实问题上，立刻会撞上三堵完全不同性质的墙（Sergey 课上把 MBRL 拆成了三个子问题）：
- **Deep Learning / Models 问题**（工业界最爱聊，因为可以疯狂堆 GPU）：模型架构强依赖具体领域——低维关节状态用 MLP 就能拟合得很好，而像素级世界模型（如视频生成模型）计算开销甚至比 MuJoCo 这类传统物理引擎还要慢几个数量级；
- **Controls / RL 问题**（大家最不爱聊，因为真的难）：哪怕手里有了一个完美无瑕的像素仿真器，**在像素空间里直接做规划或跑 Model-Free RL 依然极难且极耗时**。所以实践中往往宁愿选一个不那么逼真、但结构更简单的模型（比如低维隐状态模型，见下一讲），只为了让规划和 RL 变得好做；
- **Statistics / Algorithms 问题**（课堂上最值得深挖，因为我们真正有理论抓手）：**分布偏移（Distributional Shift）**与**模型钻空子（Model Exploitation）**。

## Distributional Shift & Model Exploitation

朴素三步法最致命的漏洞藏在第 1 步：数据集 $\mathcal{D}$ 是由基础策略 $\pi_\beta$ 采出来的，因此模型的低误差只在 $\pi_\beta$ 访问过的状态-动作分布 $p_{\pi_\beta}(\mathbf{s}_t, \mathbf{a}_t)$ 上成立。一旦我们在学出来的模型 $f_\phi$ 里优化出新策略 $\pi_f$，新策略几乎必然会走到 $\pi_\beta$ 从未踏足过的区域：

$$p_{\pi_f}(\mathbf{s}_t) \neq p_{\pi_\beta}(\mathbf{s}_t)$$

Sergey 用一张绝妙的悬崖图把这个问题讲透了：假设智能体目标是“往高处爬”，旧策略 $\pi_\beta$ 只在左侧山坡上晃悠过，于是拟合出的模型 $f_\phi$ 学到一条极其自信的规律——“往右走海拔就升高”。结果优化出来的 $\pi_f$ 一路狂奔向右，直接冲出悬崖掉进深渊！

那模仿学习里用的 DAgger 思路能救命吗？我们把三步法升级成迭代循环（**MBRL v1.0**）：

1. 用当前策略 $\pi_\beta$ 在真实环境中采数据加入 $\mathcal{D}$；
2. 在 $\mathcal{D}$ 上重拟合模型 $f_\phi(\mathbf{s}, \mathbf{a}) \approx \mathbf{s}'$；
3. 在 $f_\phi$ 中优化得到新策略 $\pi_f$；
4. 令 $\pi_\beta \leftarrow \pi_f$，回到第 1 步迭代修正模型错误。

![[assets/lec15/slide_10.png]]

迭代确实能慢慢把“冲下悬崖”的惨痛教训喂回数据集，但 **MBRL v1.0 依然会以一种更阴险的方式崩溃——Model Exploitation（模型利用 / 钻空子）**。

原因在于第 3 步不是随机在模型里评估一条轨迹，而是在对轨迹做 $\arg\max$ 优化！任何一个神经网络拟合函数，在训练数据稀疏的区域都会不可避免地出现剧烈震荡和虚假的高回报尖峰（spurious peaks）。优化器（无论是 CEM 规划器还是 PPO）就像一个专找系统 Bug 的测试员，**会主动、精准地把策略推向模型预测误差最大且高估最离谱的那个“幻觉巅峰”**。即便你把第 3 步改成“只在 $f_\phi$ 里稍微改进一点点策略”，只要没有约束，优化器照样会一头扎进那个离真实数据点不远、但虚假回报高到离谱的尖峰里，每轮都让真机去执行荒谬的动作。

（注：这种“优化器专门寻找近似函数正向误差”的机制，不仅是 Model-Based RL 的核心病根，也是后面 [[17_Offline_RL_Part1]] 里 Offline Q-Learning 爆炸的完全同一个数学根源——从本质上讲，它和图像分类里的对抗样本 *adversarial examples* 如出一辙。）

## Two Remedies: Trust Regions & Uncertainty-Aware Optimization

想拦住策略别去钻模型空子，本质上只有两条路（`lec-15.pdf` Slide 13 & `section-8.pdf` Section 1.1）：

### 1. Trust Region Constraint (Don't Change the Policy Too Much)

既然模型只在旧策略 $\pi_\beta$ 覆盖的区域附近靠谱，那就在第 3 步强行限制新策略 $\pi_f$ 不能离 $\pi_\beta$ 太远：

$$\pi_f = \arg\max_{\pi} \; \hat{J}_f(\pi) \qquad \text{s.t.} \qquad D_{\mathrm{KL}}\!\left(\pi(\cdot \mid \mathbf{s}) \,\|\, \pi_\beta(\cdot \mid \mathbf{s})\right) \le \epsilon$$

这样单次更新引发的状态访问分布偏移就被严格控住（详见 Lectures 9–10 的 TRPO 性能差分界），模型只在可信邻域内做局部外推。

### 2. Stick to Confident Regions via Probabilistic, Uncertainty-Aware Models

更治本的思路是让模型**自己知道自己哪里不懂**。把确定性点预测 $f_\phi(\mathbf{s}, \mathbf{a}) = \mathbf{s}'$ 换成概率分布模型 $p_\phi(\mathbf{s}' \mid \mathbf{s}, \mathbf{a})$（用最大似然训练，等价于最小化真实转移与模型之间的 KL 散度）：

$$\min_\phi \mathcal{L}(\phi) = \mathbb{E}_{(\mathbf{s}, \mathbf{a}) \sim \pi_\beta}\!\left[D_{\mathrm{KL}}\!\left(p(\cdot \mid \mathbf{s}, \mathbf{a}) \,\|\, p_\phi(\cdot \mid \mathbf{s}, \mathbf{a})\right)\right] \propto \sum_{i=1}^{N} -\log p_\phi(\mathbf{s}_i' \mid \mathbf{s}_i, \mathbf{a}_i)$$

并在第 3 步最大化**期望回报**（或者进一步加上显式悲观惩罚项 $-\lambda\,\mathrm{Uncertainty}(\mathbf{s}, \mathbf{a})$，形成 `section-8.pdf` Algorithm 2）：

$$\pi_p = \arg\max_{\pi} \; \mathbb{E}_{\tau \sim (\pi, p_\phi)}\!\left[\sum_{t=1}^{H} r(\mathbf{s}_t, \mathbf{a}_t)\right]$$

为什么仅仅把确定性模型换成带不确定性的概率模型、再取**期望回报**就能自动避开危险区域？看悬崖边的例子就懂了：

![[assets/lec15/slide_14.png]]

哪怕站在悬崖边缘时，模型预测的**均值位置**依然稳稳落在平地上，但只要预测方差很大（图中大红圈），高概率质量就会溢到悬崖外面摔得粉身碎骨——算出来的**期望回报**立刻暴跌！于是最大化期望回报的策略会自动往远离悬崖、模型更笃定的区域缩回来。

（注：Sergey 在 Slide 15 专门补了三个极其清醒的 caveat：① 期望值 $\neq$ 悲观值（pessimistic value），如果悬崖旁边不是跌落而是对称的高低起伏，单纯期望值未必惩罚高方差；② 期望值也 $\neq$ 乐观值（optimistic value），如果想主动探索未知区域去发现更好策略，反而需要乐观激励，这留到 [[19_Exploration]]；③ 但即便如此，先用不确定性感知模型优化期望回报，在实战中已经是一个极其有效的起点。）

## Uncertainty-Aware Neural Networks: Aleatoric vs. Epistemic

问题来了：如何让深度神经网络真正输出**靠谱的不确定性**？

### Idea 1: Output Entropy — Why a Single Probabilistic Net Fails

最直觉的做法是让单个神经网络直接输出一个概率分布（离散状态输出 softmax 分布，连续状态输出高斯均值与方差 $\mathcal{N}(\mu_\theta(\mathbf{s}, \mathbf{a}), \Sigma_\theta(\mathbf{s}, \mathbf{a}))$），然后看输出分布的熵或方差。

**但这完全不够！** 原因在于这里混淆了两种本质截然不同的不确定性：

- **Aleatoric Uncertainty（偶然不确定性 / 统计不确定性）**：数据本身固有的随机性（比如环境转移本身有风噪、掷骰子结果不可预测），即使给你无穷多训练数据也无法消除；
- **Epistemic Uncertainty（认知不确定性 / 模型不确定性）**：因为训练数据有限，我们不确定到底哪个模型参数 $\theta$ 才是真实物理规律（随着该区域数据增多，这种不确定性会收缩到 $0$）。

![[assets/lec15/slide_17.png]]

如果用单张高阶多项式或单个高斯神经网络去拟合稀疏的确定性数据点，神经网络在训练点上拟合误差几乎为 $0$，于是学出来的输出方差 $\Sigma_\theta$ 极小——到了数据空洞处，网络会在完全胡说八道的同时输出一个**极小的方差**。用 Sergey 的金句概括就是：

> *"The model is certain about the data, but we are not certain about the model."*

我们要防范 Model Exploitation，真正需要捕捉的恰恰是后者——**Epistemic Uncertainty**。

### Idea 2: Estimating Posterior over Model Parameters $p(\theta \mid \mathcal{D})$

常规神经网络训练做的是最大似然估计（MLE）或最大后验点估计（MAP）：

$$\theta_{\mathrm{MAP}} = \arg\max_\theta \log p(\theta \mid \mathcal{D}) = \arg\max_\theta \big(\log p(\mathcal{D} \mid \theta) + \log p(\theta)\big)$$

点估计把所有参数不确定性全扔掉了。贝叶斯视角的做法是直接估计**参数后验分布 $p(\theta \mid \mathcal{D})$**——这个后验分布本身的熵就刻画了 Epistemic Uncertainty！在做下一时刻状态预测时，对参数后验求边缘积分（Bayesian Model Averaging）：

$$p(\mathbf{s}_{t+1} \mid \mathbf{s}_t, \mathbf{a}_t, \mathcal{D}) = \int p(\mathbf{s}_{t+1} \mid \mathbf{s}_t, \mathbf{a}_t, \theta)\, p(\theta \mid \mathcal{D})\, d\theta$$

在数据密集区，所有与数据相容的 $\theta$ 给出几乎一致的预测，积分结果尖锐；在数据空白区，不同 $\theta$ 各执一词，积分结果自动拉宽变平，完美暴露出模型的无知。

如何实际近似高维神经网络的后验 $p(\theta \mid \mathcal{D})$？主要有两条工程路线：

#### 1. Bayesian Neural Networks (BNNs)

用变分推断（Variational Inference，详见 Lectures 11–13）把每个网络权重从标量替换成一个带均值和方差的分布，最常见的是**平均场高斯近似（mean-field Gaussian approximation）**：

$$p(\theta \mid \mathcal{D}) \approx \prod_i p(\theta_i \mid \mathcal{D}), \qquad p(\theta_i \mid \mathcal{D}) = \mathcal{N}(\mu_i, \sigma_i^2)$$

其中 $\mu_i$ 是期望权重，$\sigma_i$ 刻画该权重的不确定性（代表工作：Blundell et al. *Weight Uncertainty in Neural Networks*，以及 Gal et al. *Concrete Dropout*）。但在深度动力学模型里，独立平均场假设往往低估权重间相关性，训练调参也较繁琐。

#### 2. Bootstrap Ensembles (The Practical Workhorse of Deep MBRL)

实践中更简单、更粗暴、效果却好得惊人的方法，是**同时训 $N$ 个独立的神经网络，看看它们意见一不一致**！形式化地讲，这是用 $N$ 个 Dirac delta 脉冲组成的经验分布去近似参数后验：

$$p(\theta \mid \mathcal{D}) \approx \frac{1}{N} \sum_{i=1}^{N} \delta(\theta_i)$$

代入边缘预测积分，立刻得到极其干净的集成预测分布：

$$\int p(\mathbf{s}_{t+1} \mid \mathbf{s}_t, \mathbf{a}_t, \theta)\, p(\theta \mid \mathcal{D})\, d\theta \approx \frac{1}{N} \sum_{i=1}^{N} p(\mathbf{s}_{t+1} \mid \mathbf{s}_t, \mathbf{a}_t, \theta_i)$$

如果每个成员 $p(\mathbf{s}_{t+1} \mid \mathbf{s}_t, \mathbf{a}_t, \theta_i)$ 本身还是一个输出均值和方差的概率高斯网络（即 **Probabilistic Ensemble**，如 PETS 架构），那么整个集成就同时一网打尽了两种不确定性：**单个网络输出的方差刻画 Aleatoric Uncertainty，不同网络均值之间的分歧（disagreement）刻画 Epistemic Uncertainty**！由全方差公式（Law of Total Variance），总预测方差可以精确分解为：

$$\mathrm{Var}\!\left[\mathbf{s}_{t+1} \mid \mathbf{s}_t, \mathbf{a}_t\right] = \underbrace{\frac{1}{N}\sum_{i=1}^{N} \Sigma_{\theta_i}(\mathbf{s}_t, \mathbf{a}_t)}_{\text{Aleatoric (within-model variance)}} + \underbrace{\frac{1}{N}\sum_{i=1}^{N} \left(\mu_{\theta_i}(\mathbf{s}_t, \mathbf{a}_t) - \bar{\mu}\right)\left(\mu_{\theta_i}(\mathbf{s}_t, \mathbf{a}_t) - \bar{\mu}\right)^\top}_{\text{Epistemic (between-model disagreement)}}$$

其中 $\bar{\mu} = \frac{1}{N}\sum_{i=1}^{N}\mu_{\theta_i}(\mathbf{s}_t, \mathbf{a}_t)$。

如何让这 $N$ 个模型尽可能“相互独立”？经典统计学用 **Bootstrap 重采样**：从原数据集 $\mathcal{D}$ 中有放回地抽取 $N$ 份子数据集 $\mathcal{D}_1, \dots, \mathcal{D}_N$（每份大小仍为 $|\mathcal{D}|$），分别训练 $\theta_1, \dots, \theta_N$。但 Sergey 特别点出一条深度学习实战经验：

- 深度学习里模型数通常很小（一般 $N = 5 \sim 7 < 10$），按经典统计标准这只是个非常粗糙的后验近似；
- **实际工程中甚至连有放回重采样都不必做！** 因为神经网络的非凸损失地形、不同的随机参数初始化以及 SGD 的不同 minibatch 打乱顺序，已经足以让每个集成成员在数据稀疏区自然收敛到不同的局部解，给出非常可靠的 Epistemic Uncertainty 估计。

（注：如果你手里已经有了精准或局部线性的动力学模型，在经典最优控制里还可以直接用 **LQR / iLQR** 解析求解闭环反馈控制律；而在深度神经网络集成模型上，如何高效地做开环/闭环规划、为什么直接通过模型反传梯度会爆炸、以及如何用 Dyna / MBPO 与 Latent World Models 把模型用出最高效率，正是下一讲 [[16_Model_Based_RL_Part2]] 的主菜。）
