---
title: "Lecture 2: Behavioral Cloning & Distributional Shift"
course: "UC Berkeley CS 185/285: Deep Reinforcement Learning"
instructor: "Sergey Levine"
sources:
  - "Official Slides (Spring 2026): https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/slides/lec-2.pdf"
  - "Official Video (Spring 2026): https://www.youtube.com/watch?v=yatA09E0J00"
  - "Official Section 2 Part 2 (Spring 2026): section-2-2.pdf (Behavior Cloning Regret Proof)"
  - "Official Homework 1 (Spring 2026): hw1.pdf"
tags:
  - cs285
  - imitation-learning
  - behavioral-cloning
  - dagger
---

# Lecture 2: Behavioral Cloning & Distributional Shift

Course Hub: [[00_CS285_Course_Overview]] · Prev: [[01_Introduction]] · Next: [[03_Behavioral_Cloning_Part2]]

## From Supervised Learning to Behavioral Cloning

在正式进入 RL 之前，最自然的起点是把决策当成一个普通的监督学习问题来做：先让人类专家演示一系列操作，记录下每一步看到的观测和采取的动作，构成示范轨迹（demonstration trajectories），然后直接用最大似然估计（MLE）拟合一个策略 $\pi_\theta(\mathbf{a}_t \mid \mathbf{s}_t)$ 或 $\pi_\theta(\mathbf{a}_t \mid \mathbf{o}_t)$。这就是 **Behavioral Cloning（行为克隆，BC）**：

$$\max_\theta \; \mathbb{E}_{(\mathbf{o}_t, \mathbf{a}_t) \sim p_{\text{data}}} \left[\log \pi_\theta(\mathbf{a}_t \mid \mathbf{o}_t)\right]$$

（注：Sergey 在 2026 课上特意强调了两个容易被新手忽略的细节——第一，即使策略是确定性的，也完全可以把它看作概率分布 $\pi_\theta(\mathbf{a}_t \mid \mathbf{o}_t)$ 的特例，即把概率 $1$ 放在某一个动作上、其余为 $0$；第二，有同学追问“既然状态 $\mathbf{s}_t$ 定义得很清楚，干嘛还要关心观测 $\mathbf{o}_t$？”答案很现实：测试时策略真正能看到的往往只有传感器观测 $\mathbf{o}_t$，而神经网络从图像里抽出来的特征通常**并不是底层状态的充分统计量**，比如单张照片看不出车速。不过纯 BC 算法本身并不直接依赖底层的贝叶斯网络结构。）

从符号上看，把图像分类的 $(x, y)$ 换成 $(\mathbf{o}_t, \mathbf{a}_t)$，训练代码和监督学习几乎没有任何区别。1989 年的经典自动驾驶系统 **ALVINN** 就是这么做的：拿一个极小的三层神经网络，直接从前方道路图像预测方向盘转角。

## Does Behavioral Cloning Actually Work?

答案很微妙：**理论上它经常失败，但工程上只要耍对花招又能工作得很好。**

直接跑最朴素的 BC，通常会遇到致命的 **Distributional Shift（分布偏移 / Covariate Shift）**：训练数据全是从专家的轨迹分布 $p_{\text{data}}(\mathbf{o}_t)$ 里采出来的；但测试时控制权交给了学出来的 $\pi_\theta$，一旦 $\pi_\theta$ 犯了一丁点小错（比如车头稍微偏了一点），下一帧看到的路况就会落入训练集中从未出现过的状态分布 $p_{\pi_\theta}(\mathbf{o}_t)$。在没见过的画面上，网络更容易犯更大的错，于是误差像滚雪球一样越滚越大，直到彻底失控（compounding errors）：

$$p_{\text{data}}(\mathbf{o}_t) \neq p_{\pi_\theta}(\mathbf{o}_t)$$

![[assets/lec02/slide_20.png]]

但 2016 年 NVIDIA（Bojarski et al.）确实仅靠行为克隆就让实车在真实公路上开了起来。为什么它没有像上面说的那样一路偏进沟里？秘密不在网络架构，而在一个极其巧妙的数据采集技巧——**三相机装置（Left / Center / Right Cameras）**：

![[assets/lec02/slide_16.png]]

人类司机只正常开在车道中间，但车头同时装了左、中、右三个摄像头：
- 中间摄像头配原始方向盘转角；
- 左摄像头看到的画面，等价于“车已经偏左了一点”，于是人为给它的标签加上一个“向右修正”的转角偏移；
- 右摄像头同理加上“向左修正”的转角偏移。

这样一来，根本不用让人类司机真的把车开偏去冒险，数据集里就已经自动包含了大量的**纠偏动作（corrections）**。这个案例给我们的核心教训是：**BC 不是绝对不能用，而是必须想办法覆盖到“犯错后如何拉回来”的状态分布。**

## Just How Bad Can Compounding Errors Be? ($O(\epsilon H^2)$ Proof)

为了把“误差滚雪球”从直觉变成精确的数学结论（对应 `lec-2.pdf` Part 4 与官方 `section-2-2.pdf`），我们在全可观测设定下定义一个最简单的 0-1 代价函数：只要策略的动作和专家 $\pi^\star(\mathbf{s}_t)$ 不一致，就记一次错误（cost $= 1$）：

$$c(\mathbf{s}_t, \mathbf{a}_t) = \begin{cases} 0 & \text{if } \mathbf{a}_t = \pi^\star(\mathbf{s}_t) \\ 1 & \text{otherwise} \end{cases}$$

因此单步期望代价就是犯错概率：$\mathbb{E}_{\mathbf{a}_t \sim \pi_\theta(\cdot \mid \mathbf{s}_t)}[c(\mathbf{s}_t, \mathbf{a}_t)] = \pi_\theta(\mathbf{a}_t \neq \pi^\star(\mathbf{s}_t) \mid \mathbf{s}_t)$。

假设我们的监督学习训练得不错，在**训练分布**上的平均单步犯错率不超过 $\epsilon$：

$$\mathbb{E}_{\mathbf{s}_t \sim p_{\text{train}}(\mathbf{s}_t)}\!\left[\pi_\theta(\mathbf{a}_t \neq \pi^\star(\mathbf{s}_t) \mid \mathbf{s}_t)\right] \le \epsilon$$

注意，如果是在标准的 i.i.d. 监督学习里，测 $H$ 个样本的期望总错误数显然只是线性增长 $O(\epsilon H)$。但在 BC 里，测试状态是从 $p_{\pi_\theta}(\mathbf{s}_t)$ 采出来的，我们要界定的是：

$$\sum_{t=1}^{H} \mathbb{E}_{\mathbf{s}_t \sim p_{\pi_\theta}(\mathbf{s}_t),\,\mathbf{a}_t \sim \pi_\theta(\cdot \mid \mathbf{s}_t)}\!\left[c(\mathbf{s}_t, \mathbf{a}_t)\right]$$

### Step 1: Decomposing $p_{\pi_\theta}(\mathbf{s}_t)$

到第 $t$ 步为止，只有两种可能：要么前 $t$ 步一步都没错（概率至少为 $(1-\epsilon)^t$），此时依然稳稳停留在专家状态分布 $p_{\text{train}}(\mathbf{s}_t)$ 上；要么至少犯过一次错，掉进了某个未知的错误分布 $p_{\text{mistake}}(\mathbf{s}_t)$ 里：

$$p_{\pi_\theta}(\mathbf{s}_t) = (1-\epsilon)^t p_{\text{train}}(\mathbf{s}_t) + \big(1 - (1-\epsilon)^t\big) p_{\text{mistake}}(\mathbf{s}_t)$$

### Step 2: Bounding Total Variation Divergence

用全变差距离（Total Variation Divergence）$D_{\mathrm{TV}}(p, q) = \frac{1}{2}\sum_x |p(x)-q(x)| \le 1$ 衡量 $p_{\text{train}}$ 和 $p_{\pi_\theta}$ 偏离了多远：

$$\begin{aligned}
D_{\mathrm{TV}}(p_{\text{train}}, p_{\pi_\theta})
&= \frac{1}{2}\sum_{\mathbf{s}_t} \left|p_{\text{train}}(\mathbf{s}_t) - (1-\epsilon)^t p_{\text{train}}(\mathbf{s}_t) - \big(1-(1-\epsilon)^t\big) p_{\text{mistake}}(\mathbf{s}_t)\right| \\
&= \big(1 - (1-\epsilon)^t\big) \cdot \underbrace{\frac{1}{2}\sum_{\mathbf{s}_t}\left|p_{\text{train}}(\mathbf{s}_t) - p_{\text{mistake}}(\mathbf{s}_t)\right|}_{\le\,1} \\
&\le 1 - (1-\epsilon)^t
\end{aligned}$$

由伯努利不等式（对 $\epsilon \in [0,1]$ 有 $(1-\epsilon)^t \ge 1 - \epsilon t$），立刻得到分布偏移随时间步线性扩大：

$$D_{\mathrm{TV}}(p_{\text{train}}, p_{\pi_\theta}) \le \epsilon t$$

### Step 3: Summing Over Horizon $H$

把总期望代价里的 $p_{\pi_\theta}(\mathbf{s}_t)$ 加一项再减一项 $p_{\text{train}}(\mathbf{s}_t)$：

$$\begin{aligned}
\sum_{t=1}^{H} \sum_{\mathbf{s}_t} p_{\pi_\theta}(\mathbf{s}_t)\,\mathbb{E}_{\mathbf{a}_t}[c(\mathbf{s}_t, \mathbf{a}_t)]
&= \sum_{t=1}^{H} \left[\underbrace{\sum_{\mathbf{s}_t} p_{\text{train}}(\mathbf{s}_t)\,\mathbb{E}_{\mathbf{a}_t}[c(\mathbf{s}_t, \mathbf{a}_t)]}_{\le\,\epsilon} + \sum_{\mathbf{s}_t}\big(p_{\pi_\theta}(\mathbf{s}_t) - p_{\text{train}}(\mathbf{s}_t)\big)\underbrace{\mathbb{E}_{\mathbf{a}_t}[c(\mathbf{s}_t, \mathbf{a}_t)]}_{\le\,1}\right] \\
&\le \sum_{t=1}^{H}\Big(\epsilon + \sum_{\mathbf{s}_t}\left|p_{\pi_\theta}(\mathbf{s}_t) - p_{\text{train}}(\mathbf{s}_t)\right|\Big) \\
&= \sum_{t=1}^{H}\big(\epsilon + 2 D_{\mathrm{TV}}(p_{\pi_\theta}, p_{\text{train}})\big) \\
&\le \sum_{t=1}^{H}(\epsilon + 2\epsilon t) = \epsilon H + \epsilon H(H+1) = O(\epsilon H^2)
\end{aligned}$$

这就是 Ross et al. 的经典结论：**在最坏情况下，BC 的总误差关于时间步长 $H$ 是平方级 $O(\epsilon H^2)$ 增长的**，而不是监督学习的线性 $O(\epsilon H)$。

（注：Sergey 在这里也补了一句非常务实的反思——这个界其实偏悲观，因为它假设“一旦犯错，后面每一步都可能一直错下去”，没有考虑很多物理系统本身自带恢复能力。但反过来说，即使环境允许恢复，纯 BC 也没有机制保证模型**学会**如何恢复，因为专家演示里根本没犯过那些错。）

## Fixing Distributional Shift: DAgger

既然病根是 $p_{\text{data}}(\mathbf{o}_t) \neq p_{\pi_\theta}(\mathbf{o}_t)$，与其想办法让 $\pi_\theta$ 永远不偏离 $p_{\text{data}}$，不如反过来：**直接从 $p_{\pi_\theta}(\mathbf{o}_t)$ 采样数据，再请专家标出在这些状态下的正确动作！**

这就是 **DAgger（Dataset Aggregation, Ross et al., 2011）** 的核心循环：
1. 在当前数据集 $\mathcal{D}$ 上用监督学习训练 $\pi_\theta(\mathbf{a}_t \mid \mathbf{o}_t)$；
2. 把 $\pi_\theta$ 放到环境里实际跑一遍，收集它自己走出来的观测序列 $\mathcal{D}_\pi = \{\mathbf{o}_1, \dots, \mathbf{o}_M\}$；
3. 请人类专家给 $\mathcal{D}_\pi$ 里的每个观测标出正确的动作 $\mathbf{a}_t$；
4. 把新数据合并进原数据集：$\mathcal{D} \leftarrow \mathcal{D} \cup \mathcal{D}_\pi$，回到第 1 步。

理论上 DAgger 能把最坏误差从 $O(\epsilon H^2)$ 压回线性的 $O(\epsilon H)$——回到刚才的证明一眼就能看懂原因：BC 证明里之所以炸出 $2 D_{\mathrm{TV}}$ 这一项，是因为我们对 $p_{\text{mistake}}$ 一无所知；而只要专家能给 $p_{\pi_\theta}$ 上的任意状态标出正确动作，分布偏移就彻底消失了。

但它在真实机器人里有一个很尴尬的工程硬伤：**让人类看着一堆离线截图去标“这时候该给什么动作”往往根本做不到**。Sergey 在 2026 课上举了个很形象的例子：假设你在训一个人形机器人做后空翻（backflip），把机器人卡在半空某个奇怪的关节姿态截出来问人类“现在 30 个关节力矩该分别给多少？”，谁也标不出来（人必须处于实时闭环反馈里才能靠手感操作）。因此实战中常采用人工接管变体（如 HG-DAgger）：让策略自己跑，人类只在快出错时接管纠偏并把接管片段加进数据集。这在工程上很实用，但要注意它在理论上并不严格满足 DAgger 的分布匹配保证。

那么，如果不靠在线麻烦人类专家（不用 DAgger），只靠离线数据能不能把行为克隆做到极致？这就是下一讲 [[03_Behavioral_Cloning_Part2]] 的主题——也是当今具身智能（Diffusion Policy、Flow Matching、$\pi_0$）最火的核心战场。
