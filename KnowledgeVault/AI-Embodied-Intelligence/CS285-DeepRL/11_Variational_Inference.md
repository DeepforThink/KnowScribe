---
title: "Lecture 11: Variational Inference"
course: "UC Berkeley CS 185/285: Deep Reinforcement Learning (Spring 2026)"
instructor: "Sergey Levine"
sources:
  - "Official Slides (Spring 2026): https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/slides/lec-11.pdf"
  - "Official Video (Spring 2026): https://www.youtube.com/watch?v=62V4ailxwEs"
  - "Official Discussion Section 6 (Spring 2026): https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/sections/section-6.pdf"
tags:
  - cs285
  - variational-inference
  - elbo
  - vae
  - reparameterization-trick
---

# Lecture 11: Variational Inference

Course Hub: [[00_CS285_Course_Overview]] · Prev: [[10_Advanced_Policy_Gradients_TRPO_PPO]] · Next: [[12_Variational_Inference_in_RL]]

前十讲我们把强化学习里的策略梯度、价值函数与信赖域方法走了一遍，但从这一讲开始，视角会突然拉高一层：**强化学习、生成式策略建模、世界模型乃至人类行为建模，底层都可以统一写成“隐变量概率模型 + 变分推断（Variational Inference）”**。本讲先把这套数学工具的核心推导立扎实——从隐变量模型为什么难训，到证据下界（ELBO）的两种等价推导，再到摊销变分推断（Amortized VI）、变分自编码器（VAE）与重参数化技巧（Reparameterization Trick）。（注：Spring 2026 课堂进度将摊销变分推断与重参数化技巧放到了 [[12_Variational_Inference_in_RL]] 的开篇衔接，这里为了数学体系自洽一并完成推导，下一讲直接切入它们在生成式策略、扩散模型与控制推断中的具体应用。）

## Latent Variable Models & Why RL Needs Them

如果我们要建模一个复杂分布 $p(x)$（或条件分布 $p(y \mid x)$，比如机器人策略 $\pi(\mathbf{a} \mid \mathbf{s})$），单个高斯分布显然不够用——一旦遇到多模态数据（例如前方有一棵树，绕左走和绕右走都对，取均值却会一头撞上去），单峰参数分布就会彻底失效。

最经典的思路是引入一个不可观测的**隐变量（latent variable）** $z$：先从一个简单的先验分布 $p(z)$ 采样，再通过条件分布 $p_\theta(x \mid z)$ 生成观测 $x$。离散情况下它就是混合模型（如 Mixture of Gaussians）：

$$p_\theta(x) = \sum_z p_\theta(x \mid z)\, p(z), \qquad p_\theta(y \mid x) = \sum_z p_\theta(y \mid x, z)\, p(z)$$

推广到连续隐变量，求和变成积分——哪怕先验 $p(z) = \mathcal{N}(0, \mathbf{I})$ 极其简单，条件分布 $p_\theta(x \mid z) = \mathcal{N}(\mu_\theta(z), \sigma_\theta(z))$ 也只是一个由神经网络输出均值和方差的高斯分布，**把无数个不同位置、不同宽度的简单高斯沿 $z$ 积分叠在一起，就能拼出任意复杂的多模态边缘分布 $p_\theta(x)$**：

$$p_\theta(x) = \int p_\theta(x \mid z)\, p(z)\, dz$$

![[assets/lec11/slide_05.png]]

在强化学习中，隐变量模型几乎无处不在：
- **多模态条件策略**：将策略写成 $p_\theta(\mathbf{a} \mid \mathbf{s}) = \int p_\theta(\mathbf{a} \mid \mathbf{s}, z)\, p(z)\, dz$，隐变量 $z$ 编码了“绕左还是绕右”的高层意图，单次前向推理只需采样一个 $z \sim \mathcal{N}(0, \mathbf{I})$ 即可产生连贯的多模态动作；
- **基于模型的强化学习（POMDP / State-Space Models）**：当智能体只能看到高维图像观测 $\mathbf{o}_t$ 而非底层物理状态 $\mathbf{s}_t$ 时，隐变量序列 $\mathbf{s}_{1:H}$ 构成了具有马尔可夫转移结构 $p(\mathbf{s}_{t+1} \mid \mathbf{s}_t, \mathbf{a}_t)$ 的隐状态空间，观测由发射模型 $p_\theta(\mathbf{o}_t \mid \mathbf{s}_t)$ 生成；
- **最大熵控制与逆强化学习**：下一讲我们将把“最优行为”本身也建模为概率图上的观测变量，把规划和控制直接变成概率推断问题。

![[assets/lec11/slide_06.png]]

## Intractability of Maximum Likelihood & Exact Posteriors

模型写得很漂亮，但真要拿数据 $\{x_i\}_{i=1}^N$ 做最大似然训练（MLE）时，立刻会撞上一堵硬墙：

$$\theta^\star = \arg\max_\theta \frac{1}{N}\sum_{i=1}^N \log p_\theta(x_i) = \arg\max_\theta \frac{1}{N}\sum_{i=1}^N \log \int p_\theta(x_i \mid z)\, p(z)\, dz$$

这里有两个致命难点：
1. **积分无法解析计算**：由于 $\mu_\theta(z), \sigma_\theta(z)$ 是深度非线性神经网络，对 $z$ 的积分没有闭式解；
2. **不能直接靠先验采样做蒙特卡洛估计**：在高维隐空间里，对某个具体样本 $x_i$，绝大多数从 $p(z)$ 采出的 $z$ 都对应完全无关的样本，导致 $p_\theta(x_i \mid z) \approx 0$；更糟的是，$\log$ 是非线性函数，用有限样本直接估计 $\log \mathbb{E}_{z \sim p(z)}[p_\theta(x_i \mid z)]$ 会引入严重的下界偏差和灾难性方差。

直觉上，要想知道如何更新 $\theta$ 来解释数据点 $x_i$，我们不该漫无目的地从先验 $p(z)$ 乱猜，而应该去问：**给定已经看到的 $x_i$，最可能是哪些隐变量 $z$ 生成了它？** 也就是去求真实的**后验分布（posterior）** $p_\theta(z \mid x_i)$，再优化期望对数似然 $\mathbb{E}_{z \sim p_\theta(z \mid x_i)}[\log p_\theta(x_i, z)]$。

但求后验同样绕不开那个积分——由贝叶斯公式：

$$p_\theta(z \mid x_i) = \frac{p_\theta(x_i \mid z)\, p(z)}{p_\theta(x_i)} = \frac{p_\theta(x_i \mid z)\, p(z)}{\int p_\theta(x_i \mid z')\, p(z')\, dz'}$$

分母正是算不出来的边缘似然 $p_\theta(x_i)$！这就陷入了先有鸡还是先有蛋的死结：训练模型需要后验 $p_\theta(z \mid x_i)$，算后验又需要已经算不出来的 $p_\theta(x_i)$。

## The Evidence Lower Bound (ELBO): Two Complete Derivations

变分推断的核心思想既简单又大胆：**既然真实的复杂后验 $p_\theta(z \mid x_i)$ 算不出来，那我就干脆为每个数据点 $x_i$ 挑一个自己会算、好采样的简单近似分布 $q_i(z)$**——例如高斯分布 $q_i(z) = \mathcal{N}(\mu_i, \sigma_i)$。它虽然肯定“不对”（比如用单峰高斯去逼近双峰后验），但胜在极其好用，而且能为 $\log p_\theta(x_i)$ 构造出一个严格成立、可微可优化的下界。

![[assets/lec11/slide_11.png]]

下面给出 **ELBO（Evidence Lower Bound）** 的两条完全等价的推导路径：第一条靠 Jensen 不等式直达下界，第二条靠 KL 散度精确揭示“下界到底松了多少”。

### Derivation 1: Via Jensen's Inequality

利用 $q_i(z) / q_i(z) = 1$（要求 $q_i(z)$ 覆盖 $p_\theta(x_i, z)$ 的支撑集），把对 $z$ 的积分改写成关于 $q_i(z)$ 的期望，再对凹函数 $\log(\cdot)$ 应用 **Jensen 不等式**（$\log \mathbb{E}[Y] \ge \mathbb{E}[\log Y]$）：

$$\begin{aligned}
\log p_\theta(x_i)
&= \log \int p_\theta(x_i \mid z)\, p(z)\, dz \\
&= \log \int p_\theta(x_i \mid z)\, p(z)\, \frac{q_i(z)}{q_i(z)}\, dz \\
&= \log \mathbb{E}_{z \sim q_i(z)}\!\left[\frac{p_\theta(x_i \mid z)\, p(z)}{q_i(z)}\right] \\
&\ge \mathbb{E}_{z \sim q_i(z)}\!\left[\log \frac{p_\theta(x_i \mid z)\, p(z)}{q_i(z)}\right] \\
&= \mathbb{E}_{z \sim q_i(z)}\!\left[\log p_\theta(x_i \mid z) + \log p(z)\right] - \mathbb{E}_{z \sim q_i(z)}\!\left[\log q_i(z)\right] \\
&= \underbrace{\mathbb{E}_{z \sim q_i(z)}\!\left[\log p_\theta(x_i \mid z) + \log p(z)\right] + \mathcal{H}(q_i)}_{\mathcal{L}_i(p_\theta, q_i)}
\end{aligned}$$

其中 $\mathcal{H}(q_i) = -\mathbb{E}_{z \sim q_i(z)}[\log q_i(z)]$ 是分布 $q_i$ 的**香农熵（Entropy）**。这个推导说明了一件非常强的事情：**无论 $q_i(z)$ 选得多离谱，$\mathcal{L}_i(p_\theta, q_i)$ 永远是真实对数似然 $\log p_\theta(x_i)$ 的合法下界。**

### Derivation 2: Via Reverse KL Decomposition

Jensen 不等式只告诉我们 $\log p_\theta(x_i) \ge \mathcal{L}_i(p_\theta, q_i)$，但没告诉我们中间的差距究竟是什么，也没告诉我们什么样的 $q_i(z)$ 才算“好”。现在换个角度，直接计算近似分布 $q_i(z)$ 与真实后验 $p_\theta(z \mid x_i)$ 之间的**反向 KL 散度（Reverse KL Divergence）** $D_{\mathrm{KL}}(q_i(z) \,\|\, p_\theta(z \mid x_i))$：

$$\begin{aligned}
D_{\mathrm{KL}}\!\big(q_i(z) \,\|\, p_\theta(z \mid x_i)\big)
&= \mathbb{E}_{z \sim q_i(z)}\!\left[\log \frac{q_i(z)}{p_\theta(z \mid x_i)}\right] \\
&= \mathbb{E}_{z \sim q_i(z)}\!\left[\log \frac{q_i(z)\, p_\theta(x_i)}{p_\theta(x_i, z)}\right] \\
&= \mathbb{E}_{z \sim q_i(z)}\!\left[\log q_i(z)\right] - \mathbb{E}_{z \sim q_i(z)}\!\left[\log p_\theta(x_i \mid z) + \log p(z)\right] + \mathbb{E}_{z \sim q_i(z)}\!\left[\log p_\theta(x_i)\right] \\
&= -\mathcal{H}(q_i) - \mathbb{E}_{z \sim q_i(z)}\!\left[\log p_\theta(x_i \mid z) + \log p(z)\right] + \log p_\theta(x_i) \\
&= -\mathcal{L}_i(p_\theta, q_i) + \log p_\theta(x_i)
\end{aligned}$$

（注：第三步把 $\log p_\theta(x_i)$ 提出来是因为它不依赖于积分变量 $z$，对 $q_i(z)$ 求期望就是它自己。）移项立刻得到变分推断最核心的恒等式：

$$\log p_\theta(x_i) = \mathcal{L}_i(p_\theta, q_i) + D_{\mathrm{KL}}\!\big(q_i(z) \,\|\, p_\theta(z \mid x_i)\big)$$

这条恒等式一举说清了三个关键事实：
1. **非负性与紧致性**：因为 KL 散度恒非负 $D_{\mathrm{KL}} \ge 0$，立刻复现 $\log p_\theta(x_i) \ge \mathcal{L}_i(p_\theta, q_i)$；而且**下界与真实对数似然的间隙恰好等于 $D_{\mathrm{KL}}(q_i(z) \,\|\, p_\theta(z \mid x_i))$**。当且仅当 $q_i(z) = p_\theta(z \mid x_i)$ 时，KL 散度归零，下界取等号。
2. **为什么必须用 Reverse KL（$q$ 在前，$p$ 在后）**：在 $\mathbb{E}_{z \sim q_i}[\cdot]$ 中，采样全部来自我们自己构造的简单分布 $q_i$，而分子分母拆开后，原本算不出来的归一化常数 $\log p_\theta(x_i)$ 变成了一个与 $q_i$ 无关的常数！因此**固定 $\theta$ 最大化 $\mathcal{L}_i(p_\theta, q_i)$ 完全等价于最小化 $D_{\mathrm{KL}}(q_i(z) \,\|\, p_\theta(z \mid x_i))$**——我们无需知道 $p_\theta(z \mid x_i)$ 就能把 $q_i$ 推向它。
3. **熵项的作用**：把 Reverse KL 拆成 $D_{\mathrm{KL}}(q \,\|\, p) = -\mathbb{E}_{z \sim q}[\log p(z)] - \mathcal{H}(q)$ 来看：若没有熵项 $\mathcal{H}(q_i)$，最大化 $\mathbb{E}_{q_i}[\log p_\theta(x_i, z)]$ 会让 $q_i$ 坍缩成一个只戳在最大后验点（MAP）上的 Dirac 脉冲；正是熵项把 $q_i$ 撑开，迫使它匹配整个后验分布的宽度。

### Classic Variational EM & Its Scalability Bottleneck

有了这个统一目标 $\max_{\theta, \{q_i\}} \frac{1}{N}\sum_{i=1}^N \mathcal{L}_i(p_\theta, q_i)$，最朴素的训练算法是交替对每个样本 $x_i$ 执行梯度上升（本质上是变分 EM）：
- **M-step（更新生成模型 $\theta$）**：从当前 $q_i(z)$ 采样 $z \sim q_i(z)$，因为 $\log p(z)$ 和 $\mathcal{H}(q_i)$ 不依赖 $\theta$，直接用单样本估计 $\nabla_\theta \mathcal{L}_i \approx \nabla_\theta \log p_\theta(x_i \mid z)$ 更新 $\theta \leftarrow \theta + \alpha \nabla_\theta \mathcal{L}_i$；
- **E-step（更新变分参数 $\mu_i, \sigma_i$）**：对 $q_i(z) = \mathcal{N}(\mu_i, \sigma_i)$ 计算 $\nabla_{\mu_i} \mathcal{L}_i, \nabla_{\sigma_i} \mathcal{L}_i$ 并做梯度上升，把下界推紧。

问题在哪？数一数总参数量就明白了：

$$\text{Total parameters} = |\theta| + \big(|\mu_i| + |\sigma_i|\big) \times N$$

每个数据点都要单独维护一套变分参数 $(\mu_i, \sigma_i)$！在百万级图像或轨迹数据集上，参数量随 $N$ 线性爆炸，而且测试时来了一个新样本 $x_{\text{new}}$，还得临时重新跑一轮优化才能推断它的隐变量。

## Amortized Variational Inference & The VAE Objective

深度学习给出的解法优雅至极——**摊销变分推断（Amortized Variational Inference）**：不再为每个 $x_i$ 死记硬背各自的 $(\mu_i, \sigma_i)$，而是训练一个共享参数的**推断网络（Encoder）** $q_\phi(z \mid x) = \mathcal{N}(\mu_\phi(x), \sigma_\phi(x))$，直接把任意输入 $x$ 映射为它的近似后验分布参数。总参数量立刻降为常数 $|\theta| + |\phi|$，彻底与数据集规模 $N$ 解耦，推理也变成了一次前向传播。

同时，把 ELBO 中的先验项 $\log p(z)$ 与熵项 $\mathcal{H}(q_\phi(z \mid x_i))$ 合并，能得到更紧凑、在工程中更常用的 **VAE 目标形式**：

$$\begin{aligned}
\mathcal{L}_i(\theta, \phi)
&= \mathbb{E}_{z \sim q_\phi(z \mid x_i)}\!\left[\log p_\theta(x_i \mid z)\right] + \underbrace{\mathbb{E}_{z \sim q_\phi(z \mid x_i)}\!\left[\log p(z) - \log q_\phi(z \mid x_i)\right]}_{-D_{\mathrm{KL}}(q_\phi(z \mid x_i) \,\|\, p(z))} \\
&= \underbrace{\mathbb{E}_{z \sim q_\phi(z \mid x_i)}\!\left[\log p_\theta(x_i \mid z)\right]}_{\text{Reconstruction Term}} - \underbrace{D_{\mathrm{KL}}\!\big(q_\phi(z \mid x_i) \,\|\, p(z)\big)}_{\text{Prior Regularization}}
\end{aligned}$$

这两项配合得天衣无缝：
- **重构项**逼着 Encoder 把 $x_i$ 的关键信息编码进 $z$，并让 Decoder $p_\theta(x_i \mid z)$ 能准确还原 $x_i$；
- **KL 正则项**把所有样本的编码分布 $q_\phi(z \mid x_i)$ 都拉向标准正态先验 $p(z) = \mathcal{N}(0, \mathbf{I})$（当 $q_\phi$ 为对角高斯 $\mathcal{N}(\mu, \operatorname{diag}(\sigma^2))$ 时，该 KL 散度有精确闭式解，无需采样估计）：

$$D_{\mathrm{KL}}\!\big(\mathcal{N}(\mu, \operatorname{diag}(\sigma^2)) \,\|\, \mathcal{N}(0, \mathbf{I})\big) = \frac{1}{2}\sum_{d=1}^{D}\left(\mu_d^2 + \sigma_d^2 - \log \sigma_d^2 - 1\right)$$

（注：正是因为 KL 正则项把训练时编码器的隐空间整体对齐到了 $p(z)$，测试时我们才能直接抛开 Encoder，从 $z \sim \mathcal{N}(0, \mathbf{I})$ 采样再喂给 Decoder $p_\theta(x \mid z)$ 生成全新样本。）

## Gradients Through Sampling: Reparameterization Trick vs. REINFORCE

更新 Decoder 参数 $\theta$ 很直接，梯度可以直接穿进期望里：$\nabla_\theta \mathcal{L}_i = \mathbb{E}_{z \sim q_\phi}[\nabla_\theta \log p_\theta(x_i \mid z)]$。但更新 Encoder 参数 $\phi$ 时，老熟人又出现了——**期望的采样分布本身依赖于待优化参数 $\phi$**！记 $r(x_i, z) = \log p_\theta(x_i \mid z)$（若用未合并形式则为 $\log p_\theta(x_i \mid z) + \log p(z)$），我们需要求：

$$\nabla_\phi J(\phi) = \nabla_\phi \mathbb{E}_{z \sim q_\phi(z \mid x_i)}\!\left[r(x_i, z)\right]$$

这里有两条截然不同的路可以走：

### Path A: Score-Function Estimator (REINFORCE / Policy Gradient)

直接复用 [[05_Policy_Gradients]] 里的 Log-Derivative Trick，把 $q_\phi(z \mid x_i)$ 当成策略、把 $r(x_i, z)$ 当成黑盒奖励：

$$\nabla_\phi J(\phi) = \mathbb{E}_{z \sim q_\phi(z \mid x_i)}\!\left[\nabla_\phi \log q_\phi(z \mid x_i)\, r(x_i, z)\right] \approx \frac{1}{M}\sum_{j=1}^M \nabla_\phi \log q_\phi(z_j \mid x_i)\, r(x_i, z_j)$$

它的好处是完全不要求 $r(x_i, z)$ 对 $z$ 可微，因此**既能处理连续隐变量也能处理离散隐变量**；但代价是**方差极大**——因为它把 $r(x_i, z)$ 当作彻底的黑盒，只看采样点的标量高低去盲目推拉概率，需要大样本量 $M$、精心设计的 Baseline 和极小的学习率。

### Path B: The Reparameterization Trick (Pathwise Derivative)

在 VAE 里，$r(x_i, z) = \log p_\theta(x_i \mid z)$ 根本不是黑盒，而是一个对 $z$ 完全可微的神经网络！既然 $q_\phi(z \mid x) = \mathcal{N}(\mu_\phi(x), \operatorname{diag}(\sigma_\phi(x)^2))$ 是连续高斯分布，我们可以把“随机性”剥离到与 $\phi$ 无关的标准噪声 $\epsilon \sim \mathcal{N}(0, \mathbf{I})$ 上，将采样写成一个确定性可微变换：

$$z = g_\phi(\epsilon, x_i) = \mu_\phi(x_i) + \sigma_\phi(x_i) \odot \epsilon, \qquad \epsilon \sim \mathcal{N}(0, \mathbf{I})$$

代入期望，分布不再依赖 $\phi$，梯度可以直接穿透期望并利用链式法则直达 $r(x_i, z)$ 内部：

$$\nabla_\phi J(\phi) = \nabla_\phi \mathbb{E}_{\epsilon \sim \mathcal{N}(0, \mathbf{I})}\!\left[r\big(x_i, \mu_\phi(x_i) + \sigma_\phi(x_i) \odot \epsilon\big)\right] = \mathbb{E}_{\epsilon \sim \mathcal{N}(0, \mathbf{I})}\!\left[\nabla_\phi r\big(x_i, \mu_\phi(x_i) + \sigma_\phi(x_i) \odot \epsilon\big)\right]$$

用单样本蒙特卡洛（$M=1$ 在实践中就已经非常稳定）就能直接交给 PyTorch 自动微分：

```python
import torch

def vae_loss(x, encoder, decoder):
    mu, log_var = encoder(x)                     # q_phi(z | x)
    std = torch.exp(0.5 * log_var)
    eps = torch.randn_like(std)                  # epsilon ~ N(0, I), independent of phi
    z = mu + std * eps                           # reparameterization trick
    recon_log_prob = decoder(z).log_prob(x).sum(dim=-1)
    kl = 0.5 * torch.sum(mu.pow(2) + log_var.exp() - log_var - 1.0, dim=-1)
    return -(recon_log_prob - kl).mean()         # minimize negative ELBO
```

两种梯度估计器的核心对比（与官方 `section-6.pdf` Table 1 完全一致）：

| Property | Policy Gradient (REINFORCE / Score-Function) | Reparameterization Trick (Pathwise) |
| :--- | :--- | :--- |
| **Estimator** | $\frac{1}{M}\sum_{j=1}^M \nabla_\phi \log q_\phi(z_j \mid x_i)\, r(x_i, z_j)$ | $\frac{1}{M}\sum_{j=1}^M \nabla_\phi r\big(x_i, \mu_\phi(x_i) + \sigma_\phi(x_i) \odot \epsilon_j\big)$ |
| **Differentiability of $r$** | Not required (black-box) | Required ($\nabla_z r(x_i, z)$ must exist) |
| **Latent Variable Types** | Discrete & Continuous | Continuous only |
| **Gradient Variance** | High (needs baselines, large $M$, tiny lr) | Low ($M=1$ sample per data point works well) |

（注：这一对比在后面 [[13_Control_as_Inference]] 推导 **Soft Actor-Critic (SAC)** 时还会再次登场——SAC 之所以在连续动作空间比普通 Actor-Critic 稳定得多，核心之一就是用重参数化技巧把策略梯度直接穿过可微的 Critic 网络 $Q_\phi(\mathbf{s}, \mathbf{a})$。）

搭好了变分推断与重参数化的数学底座，下一讲 [[12_Variational_Inference_in_RL]] 我们先看 VAE 如何延伸到条件策略、扩散/流匹配与隐状态空间模型，再迎来一个令人拍案叫绝的转折：**把强化学习里的“最优控制与规划”本身，改写成一张带最优性变量的概率图模型。**
