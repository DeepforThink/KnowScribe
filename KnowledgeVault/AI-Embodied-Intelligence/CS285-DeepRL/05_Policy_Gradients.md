---
title: "Lecture 5: Policy Gradients"
course: "UC Berkeley CS 185/285: Deep Reinforcement Learning (Spring 2026)"
instructor: "Sergey Levine"
sources:
  - "Official Slides (Spring 2026): https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/slides/lec-5.pdf"
  - "Official Video (Spring 2026, 100% spoken transcript aligned): https://www.youtube.com/watch?v=S0D9REIVdg4"
  - "Official Discussion Section 3 (Spring 2026): https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/sections/section-3.pdf"
  - "Official Homework 2 (Spring 2026): https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/homeworks/hw2.pdf"
tags:
  - cs285
  - reinforcement-learning
  - policy-gradients
  - reinforce
---

# Lecture 5: Policy Gradients

Course Hub: [[00_CS285_Course_Overview]] · Prev: [[04_RL_Basics]] · Next: [[06_Actor_Critic]]

Sergey 在 Spring 2026 开场时说了句很有时代感的话：以前很多 RL 课程不会从 Policy Gradients 讲起，觉得它既小众方差又大；但放到今天，**Policy Gradients 反而成了最核心的算法家族——你最近用过的几乎所有推理大语言模型（LLM RL / RLHF / GRPO），底层全是用 Policy Gradients 训出来的。**

## Direct Policy Differentiation & REINFORCE

回顾上一讲定义的 RL 目标（有限步长 $H$）：

$$\theta^\star = \arg\max_\theta \underbrace{\mathbb{E}_{\tau \sim p_\theta(\tau)}\!\left[\sum_{t=1}^{H} r(\mathbf{s}_t, \mathbf{a}_t)\right]}_{J(\theta)}, \qquad p_\theta(\tau) = p(\mathbf{s}_1)\prod_{t=1}^{H}\pi_\theta(\mathbf{a}_t \mid \mathbf{s}_t)\, p(\mathbf{s}_{t+1} \mid \mathbf{s}_t, \mathbf{a}_t)$$

简记整条轨迹总回报为 $r(\tau) = \sum_{t=1}^{H} r(\mathbf{s}_t, \mathbf{a}_t)$。评估当前策略很简单，跑 $N$ 条轨迹取平均即可：$J(\theta) \approx \frac{1}{N}\sum_{i=1}^N r(\tau^{(i)})$。

但要对 $J(\theta)$ 做梯度上升 $\theta \leftarrow \theta + \alpha \nabla_\theta J(\theta)$，立刻会撞上一堵墙：你不能先采样再求导，因为一旦轨迹采出来，$r(\tau^{(i)})$ 只是环境吐出的固定数字，对 $\theta$ 求导恒为 $0$——真正依赖 $\theta$ 的是采样分布 $p_\theta(\tau)$。另一方面，你把动作丢进物理仿真器或真实世界，PyTorch 根本不知道环境内部怎么算的，也没法直接反传梯度。（Sergey 顺带提了一句：确实有人硬把整个物理仿真器写成可微 PyTorch 代码，但现实世界显然不可微，而且就算仿真器可微，长程展开反传也极易梯度爆炸。）

破局的关键（官方 `section-3.pdf` 总结得极透彻）是把**“期望的梯度” $\nabla_\theta \mathbb{E}_{\tau \sim p_\theta}[r(\tau)]$** 改写成**“某个量的期望” $\mathbb{E}_{\tau \sim p_\theta}[\,?\,\,]$**，这样就能合法地用采样来估计梯度了。利用恒等式 $p_\theta(\tau)\nabla_\theta \log p_\theta(\tau) = \nabla_\theta p_\theta(\tau)$（Log-Derivative Trick）：

$$\nabla_\theta J(\theta) = \int \nabla_\theta p_\theta(\tau)\, r(\tau)\, d\tau = \int p_\theta(\tau)\,\nabla_\theta \log p_\theta(\tau)\, r(\tau)\, d\tau = \mathbb{E}_{\tau \sim p_\theta(\tau)}\!\left[\nabla_\theta \log p_\theta(\tau)\, r(\tau)\right]$$

把 $\log p_\theta(\tau)$ 展开，连乘变成连加，所有不依赖 $\theta$ 的未知环境项求导后全部清零：

$$\nabla_\theta \log p_\theta(\tau) = \underbrace{\nabla_\theta \log p(\mathbf{s}_1)}_{=\,0} + \sum_{t=1}^{H} \nabla_\theta \log \pi_\theta(\mathbf{a}_t \mid \mathbf{s}_t) + \underbrace{\sum_{t=1}^{H} \nabla_\theta \log p(\mathbf{s}_{t+1} \mid \mathbf{s}_t, \mathbf{a}_t)}_{=\,0} = \sum_{t=1}^{H} \nabla_\theta \log \pi_\theta(\mathbf{a}_t \mid \mathbf{s}_t)$$

最后唯一留下的恰好就是我们自己知道的策略 $\pi_\theta$！用 $N$ 条采样轨迹做蒙特卡洛估计，即得 **REINFORCE**（Williams, 1992；Sergey 吐槽它其实是个极其拗口的缩写，不用背全称）：

$$\nabla_\theta J(\theta) \approx \frac{1}{N} \sum_{i=1}^{N} \left(\sum_{t=1}^{H} \nabla_\theta \log \pi_\theta(\mathbf{a}_t^{(i)} \mid \mathbf{s}_t^{(i)})\right)\left(\sum_{t=1}^{H} r(\mathbf{s}_t^{(i)}, \mathbf{a}_t^{(i)})\right)$$

（注：为什么非得用采样估计而不直接枚举所有轨迹算积分？因为我们在真实世界里可以**生成样本**，但根本不知道某条轨迹出现的真实概率 $p_\theta(\tau)$ 是多少，只能靠采样！）

![[assets/lec05/slide_07.png]]

## Understanding Policy Gradients: Weighted MLE, Gaussians & POMDPs

把 Policy Gradient 和模仿学习中的最大似然（MLE）并排放在一起看，直觉瞬间就通了：

$$\nabla_\theta J(\theta) \approx \frac{1}{N}\sum_{i=1}^{N}\left(\sum_{t=1}^{H}\nabla_\theta \log \pi_\theta(\mathbf{a}_t^{(i)} \mid \mathbf{s}_t^{(i)})\right) r(\tau^{(i)}) \qquad \text{vs.} \qquad \nabla_\theta J_{\mathrm{ML}}(\theta) \approx \frac{1}{N}\sum_{i=1}^{N}\left(\sum_{t=1}^{H}\nabla_\theta \log \pi_\theta(\mathbf{a}_t^{(i)} \mid \mathbf{s}_t^{(i)})\right)$$

MLE 假设数据里全是专家示范，所以一视同仁地拉高所有动作的对数概率；而 Policy Gradient 的数据是自己跑出来的，好坏参半，于是**用轨迹回报 $r(\tau^{(i)})$ 给 MLE 梯度加权**——好的轨迹拉高概率，差的轨迹压低概率。说白了，Policy Gradient 就是把“试错学习（trial and error）”写成了梯度上升。

![[assets/lec05/slide_10.png]]

具体到连续动作控制（如驱动人形机器人奔跑），策略常参数化为多元高斯 $\pi_\theta(\mathbf{a}_t \mid \mathbf{s}_t) = \mathcal{N}(f_\theta(\mathbf{s}_t), \Sigma)$，对数概率就是带协方差权重的负平方误差：

$$\log \pi_\theta(\mathbf{a}_t \mid \mathbf{s}_t) = -\frac{1}{2}\|f_\theta(\mathbf{s}_t) - \mathbf{a}_t\|_\Sigma^2 + \text{const} \quad\Longrightarrow\quad \nabla_\theta \log \pi_\theta(\mathbf{a}_t \mid \mathbf{s}_t) = -\left(\frac{\partial f_\theta(\mathbf{s}_t)}{\partial \theta}\right)^\top \Sigma^{-1}\!\left(f_\theta(\mathbf{s}_t) - \mathbf{a}_t\right)$$

（注：`lec-5.pdf` Slide 11 的导数前多保留了一个常数系数 $\frac{1}{2}$，课上也有同学当场问起常数因子的问题；严格对二次型求导时 $2$ 与 $\frac{1}{2}$ 抵消，工程中直接靠自动微分对 $-\frac{1}{2}\|f_\theta(\mathbf{s}_t)-\mathbf{a}_t\|_\Sigma^2$ 反传即可。）

此外，回看上面的推导过程：**我们从头到尾没有用过一次马尔可夫性质！** 把状态 $\mathbf{s}_t$ 换成部分观测 $\mathbf{o}_t$，对隐状态边缘化后公式形式完全不变：

$$\nabla_\theta J(\theta) \approx \frac{1}{N} \sum_{i=1}^{N} \left(\sum_{t=1}^{H} \nabla_\theta \log \pi_\theta(\mathbf{a}_t^{(i)} \mid \mathbf{o}_t^{(i)})\right)\left(\sum_{t=1}^{H} r(\mathbf{s}_t^{(i)}, \mathbf{a}_t^{(i)})\right)$$

因此纯 Policy Gradient **无需任何修改就能直接用在 POMDP 中**。

![[assets/lec05/slide_13.png]]

## Why Vanilla Policy Gradient Breaks: High Variance

课上有同学立刻敏锐地追问了一个直击要害的问题：*“上面说正回报拉高、负回报压低，那如果我把奖励函数整体加上 $+1000000$ 呢？”*

加常数显然不改变最优策略（$\arg\max f(x) = \arg\max (f(x)+10^6)$），但在有限样本的 REINFORCE 里却会引发灾难：原本差轨迹是 $-10$、好轨迹是 $+1$ 和 $+2$，整体平移后全部变成巨大的正数——策略会同时拼命拉高所有轨迹（包括最差那条！）的概率，只是好轨迹多拉了百万分之一，更新方向几乎全被噪声淹没。

同样地，看残局下棋（赢 $+1$，输 $-1$）：因为乘的是整局总回报，开局神之一手可能因为终局失误被乘上 $-1$，开局臭棋也可能因为对手后来犯蠢被乘上 $+1$。虽然 $N \to \infty$ 时这些噪声会在期望里抵消，但有限样本下梯度**方差极高（high variance）**，不降方差基本没法用。

![[assets/lec05/slide_14.png]]

## Variance Reduction: Causality, Baselines & Discounting

### 1. Causality: Reward-to-Go

时刻 $t$ 做的动作不可能改变过去 $t' < t$ 已经拿到的奖励（注意 **Causality $\neq$ Markov property**：马尔可夫性是可能不成立的假设，因果律只要没有时间旅行就永远成立）。把求和展开后直接丢掉 $t' < t$ 的历史奖励，只保留未来累积回报 **Reward-to-Go** $\hat{Q}_t^{(i)} = \sum_{t'=t}^{H} r(\mathbf{s}_{t'}^{(i)}, \mathbf{a}_{t'}^{(i)})$：

$$\nabla_\theta J(\theta) \approx \frac{1}{N}\sum_{i=1}^{N} \sum_{t=1}^{H} \nabla_\theta \log \pi_\theta(\mathbf{a}_t^{(i)} \mid \mathbf{s}_t^{(i)}) \underbrace{\left(\sum_{t'=t}^{H} r(\mathbf{s}_{t'}^{(i)}, \mathbf{a}_{t'}^{(i)})\right)}_{\hat{Q}_t^{(i)}}$$

求和项数变少，方差随之下降；而且它在期望上**严格无偏**（官方 `section-3.pdf` 给出了完整证明：对任意 $t' < t$，用重期望拆开过去 $\tau_{1:t'}$ 与当前动作 $\mathbf{a}_t$）：

$$\begin{aligned}
\mathbb{E}_{\tau}\!\left[\nabla_\theta \log \pi_\theta(\mathbf{a}_t \mid \mathbf{s}_t)\, r(\mathbf{s}_{t'}, \mathbf{a}_{t'})\right]
&= \mathbb{E}_{\tau_{1:t'}}\!\left[r(\mathbf{s}_{t'}, \mathbf{a}_{t'}) \cdot \mathbb{E}_{\mathbf{s}_t \mid \tau_{1:t'}}\!\left[\underbrace{\mathbb{E}_{\mathbf{a}_t \sim \pi_\theta(\cdot \mid \mathbf{s}_t)}\!\left[\nabla_\theta \log \pi_\theta(\mathbf{a}_t \mid \mathbf{s}_t)\right]}_{=\,\nabla_\theta \int \pi_\theta(\mathbf{a}_t \mid \mathbf{s}_t)\,d\mathbf{a}_t \,=\, \nabla_\theta 1 \,=\, 0}\right]\right] = 0
\end{aligned}$$

（注：把 Reward-to-Go 记作 $\hat{Q}_t^{(i)}$ 是为下一讲铺路——它正是动作价值函数 $Q^\pi(\mathbf{s}_t, \mathbf{a}_t)$ 的单样本蒙特卡洛估计。）

### 2. Baselines & Optimal Minimum-Variance Baseline

为了解决奖励平移问题，从回报里减去一个基线 $b$（如平均回报），让高于平均的变正、低于平均的变负：

$$\nabla_\theta J(\theta) \approx \frac{1}{N}\sum_{i=1}^{N} \nabla_\theta \log p_\theta(\tau^{(i)})\,\big(r(\tau^{(i)}) - b\big)$$

这依然**严格无偏**，因为多出来的项在期望里恒为零：

$$\mathbb{E}_{\tau}\!\left[\nabla_\theta \log p_\theta(\tau)\, b\right] = b \int \nabla_\theta p_\theta(\tau)\, d\tau = b\,\nabla_\theta \int p_\theta(\tau)\, d\tau = b\,\nabla_\theta 1 = 0$$

同理，把常数 $b$ 换成**任意只依赖状态 $\mathbf{s}_t$（不依赖动作 $\mathbf{a}_t$）的函数 $b(\mathbf{s}_t)$** 也依然严格无偏——也就是说，哪怕用神经网络拟合的价值函数 $\hat{V}_\phi^\pi(\mathbf{s}_t)$ 拟合得不准，作为基线减去也**不会引入任何偏差**（但如果基线依赖 $\mathbf{a}_t$，就提不出动作期望之外，会立刻引入偏差）。

那么理论上让方差最小的**最优基线** $b^\star$ 是多少？记 $g(\tau) = \nabla_\theta \log p_\theta(\tau)$，由于 $\mathrm{Var}[g(r-b)] = \mathbb{E}[g^2(r-b)^2] - (\nabla_\theta J)^2$ 中第二项与 $b$ 无关，只对第一项关于 $b$ 求导并令其为 $0$：

$$\frac{d}{db}\Big(\mathbb{E}[g^2 r^2] - 2b\,\mathbb{E}[g^2 r] + b^2\,\mathbb{E}[g^2]\Big) = -2\,\mathbb{E}[g^2 r] + 2b\,\mathbb{E}[g^2] = 0 \quad\Longrightarrow\quad b^\star = \frac{\mathbb{E}[g(\tau)^2\, r(\tau)]}{\mathbb{E}[g(\tau)^2]}$$

直觉上，$b^\star$ 是**按梯度幅值平方加权后的期望回报**（高维参数下每个分量对应不同的 $b_j^\star$，算起来太麻烦，所以实战中大多直接用状态价值函数 $\hat{V}_\phi^\pi(\mathbf{s}_t)$ 近似）。

### 3. Discounting & Advantage Normalization (`section-3.pdf` & `hw2.pdf`)

在 Reward-to-Go 中引入折扣因子 $\gamma \in [0, 1]$ 可以压低遥远未来的高方差噪声。注意区分两种写法：
- 绝对折扣 $\sum_{t'=t}^{H-1} \gamma^{t'} r(\mathbf{s}_{t'}, \mathbf{a}_{t'})$：会提出来一个 $\gamma^t$ 乘在 $\nabla_\theta \log \pi_\theta(\mathbf{a}_t \mid \mathbf{s}_t)$ 上，导致策略越往轨迹后半段越不在乎；
- **相对折扣（实战标配）** $\sum_{t'=t}^{H-1} \gamma^{t'-t} r(\mathbf{s}_{t'}, \mathbf{a}_{t'})$：平等对待轨迹上每一步决策，只对“距离当前更远的未来奖励”打折。

另外，HW2 里还会用到 **Advantage Normalization**（`-na`）：把 batch 内的优势 $\hat{A}_t = \hat{Q}_t - b(\mathbf{s}_t)$ 标准化为 $\frac{\hat{A}_t - \mu}{\sigma + \varepsilon}$。它严格来说是有偏的（想想 batch size $=1$ 时优势恒为 $0$），但在大 batch 下偏差极小、能极大稳定学习率，实战里几乎必开。

## Practical Implementation with Automatic Differentiation

直接按公式对每个 $(i,t)$ 单独求 $\nabla_\theta \log \pi_\theta$ 再加权求和效率极低。工程上只需构造一个标量**伪损失（Pseudo-Loss）**，使它的梯度恰好等于策略梯度（注意 $\hat{A}_t$ 必须 `detach()` 当常量）：

$$\mathcal{L}(\theta) = -\frac{1}{N}\sum_{i=1}^{N}\sum_{t=1}^{H} \log \pi_\theta(\mathbf{a}_t^{(i)} \mid \mathbf{s}_t^{(i)})\, \operatorname{sg}\!\big(\hat{A}_t^{(i)}\big)$$

离散动作就是加权 Cross-Entropy，连续高斯动作就是加权 MSE：

```python
import torch
import torch.nn.functional as F

def policy_gradient_loss(policy_net, states, actions, advantages, discrete=True):
    adv = advantages.detach()  # treat return/advantage as constant weight
    if discrete:
        neg_log_probs = F.cross_entropy(policy_net(states), actions, reduction="none")
    else:
        neg_log_probs = -policy_net(states).log_prob(actions)
    return torch.mean(neg_log_probs * adv)
```

（注：别拿这里的 `loss` 数值去判断训练好坏——因为每次迭代数据分布都在变且优势均值接近 $0$，看 **Eval Return** 才算数！另外，由于梯度噪声极大，Policy Gradient 需要比监督学习大得多的 batch，但 on-policy 特性又让大 batch 拖慢样本效率；学习率也很难调，Adam 勉强可用，真正系统解决步长问题要靠后面的自然梯度 / TRPO / PPO。）

## Preview: Poor Conditioning & Natural Policy Gradient

在连续动作空间里，即使方差降下来了，一阶梯度上升还有一个隐蔽的数值毛病：**病态条件（Poor Conditioning）**。以一维高斯策略 $\pi_{k,\sigma}(a\mid s) = \mathcal{N}(ks, \sigma^2)$ 为例，对 $\sigma$ 求导会产生 $\propto 1/\sigma^3$ 项，随着 $\sigma \to 0$，$\sigma$ 方向的梯度彻底淹没 $k$ 方向的梯度。

根因在于一阶梯度上升等价于在**参数空间的欧氏球** $\|\theta' - \theta\|_2^2 \le \epsilon$ 内优化线性目标，而不同参数对策略分布的撬动幅度天差地别。把约束换成参数化无关的 **KL 散度** $D_{\mathrm{KL}}(\pi_{\theta'} \| \pi_\theta) \le \epsilon$ 并做二阶泰勒展开，二阶曲率恰好是 **Fisher Information Matrix** $\mathbf{F} = \mathbb{E}_{\pi_\theta}[\nabla_\theta \log \pi_\theta \nabla_\theta \log \pi_\theta^\top]$，解出 **Natural Policy Gradient** 更新：

$$\theta \leftarrow \theta + \alpha\, \mathbf{F}^{-1} \nabla_\theta J(\theta)$$

用共轭梯度近似 $\mathbf{F}^{-1}g$ 并由 $\epsilon$ 自动定步长就是 **TRPO**，用 Clipped 目标进一步简化就是 **PPO**（详见 Lectures 9–10）。而眼前更紧迫的问题是：单样本蒙特卡洛回报 $\hat{Q}_t^{(i)}$ 方差依然太大——下一讲 **Actor-Critic** 就用学出来的 Critic 替换它，正式进入 Bias-Variance Tradeoff 与 GAE-$\lambda$。
