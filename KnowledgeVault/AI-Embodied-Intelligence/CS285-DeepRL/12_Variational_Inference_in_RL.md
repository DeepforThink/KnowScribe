---
title: "Lecture 12: Variational Inference in RL & Control as Inference"
course: "UC Berkeley CS 185/285: Deep Reinforcement Learning (Spring 2026)"
instructor: "Sergey Levine"
sources:
  - "Official Slides (Spring 2026): https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/slides/lec-12.pdf"
  - "Official Video (Spring 2026): https://www.youtube.com/watch?v=998Zp-fHniU"
  - "Official Discussion Section 6 (Spring 2026): https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/sections/section-6.pdf"
tags:
  - cs285
  - variational-inference
  - vae
  - state-space-models
  - control-as-inference
  - message-passing
---

# Lecture 12: Variational Inference in RL & Control as Inference

Course Hub: [[00_CS285_Course_Overview]] · Prev: [[11_Variational_Inference]] · Next: [[13_Control_as_Inference]]

上一讲我们把变分推断、ELBO 与重参数化技巧推导完毕。这一讲沿着 Spring 2026 `lec-12.pdf` 推进两条主线：前半场把摊销变分推断落地到强化学习里最常用的三类生成模型——**表征学习与条件 VAE（多模态策略）**、**扩散与流匹配（Hierarchical VAE 视角）**以及**隐状态空间模型（State-Space Models）**；后半场则彻底切换维度，介绍 **Control as Inference**：把整个序贯决策与规划问题写成一张带“最优性变量”的概率图模型，并推导出它的后向消息传递、软最优策略与前向消息传递。

## Generative Models in RL: VAEs, Diffusion & State-Space Models

先看完整的 **Variational Autoencoder (VAE)** 计算图：输入 $x_i$ 经编码器 $q_\phi(z \mid x_i)$ 输出均值 $\mu_\phi(x_i)$ 与标准差 $\sigma_\phi(x_i)$，通过重参数化 $z = \mu_\phi(x_i) + \sigma_\phi(x_i) \odot \epsilon$ 送入解码器 $p_\theta(x_i \mid z)$，同时最大化重构似然与最小化先验 KL 散度：

$$\max_{\theta, \phi}\; \frac{1}{N}\sum_{i=1}^N \Big[\log p_\theta\big(x_i \mid \mu_\phi(x_i) + \epsilon\,\sigma_\phi(x_i)\big) - D_{\mathrm{KL}}\!\big(q_\phi(z \mid x_i) \,\|\, p(z)\big)\Big], \qquad \epsilon \sim \mathcal{N}(0, \mathbf{I})$$

![[assets/lec12/slide_11.png]]

在强化学习中，这个基本框架衍生出四种极其重要的用法：

### 1. Representation Learning & Prior Data ($\beta$-VAE)

在高维像素输入（如相机图像）下直接做 RL 极费样本，可以先用大量无奖励的历史图像数据训练一个 VAE（或给 KL 项加权重 $\beta$ 的 **$\beta$-VAE**，Higgins et al., 2017），把高维观测 $\mathbf{o}_t$ 压缩成低维、解耦的隐表征 $z_t = \mu_\phi(\mathbf{o}_t)$，再在隐空间上跑标准 RL。这样做既压缩了冗余像素，也天然提供了一条利用无标注先验数据的路径。

### 2. Conditional VAEs for Multimodal Imitation Learning

回到模仿学习与策略建模：我们关心的不是无条件分布 $p(x)$，而是给定状态 $\mathbf{s}$ 下的条件动作分布 $\pi(\mathbf{a} \mid \mathbf{s})$（一般写作 $p(y \mid x)$）。只需把编码器、解码器和（可选的）先验全部加上条件 $x_i$，就得到 **Conditional VAE (CVAE)** 的 ELBO：

$$\max_{\theta, \phi}\; \frac{1}{N}\sum_{i=1}^N \Big[\log p_\theta\big(y_i \mid x_i,\; \mu_\phi(x_i, y_i) + \epsilon\,\sigma_\phi(x_i, y_i)\big) - D_{\mathrm{KL}}\!\big(q_\phi(z \mid x_i, y_i) \,\|\, p(z \mid x_i)\big)\Big]$$

注意测试时的细节：训练时编码器同时看 $(x_i, y_i)$（例如状态 + 专家动作）来推断隐变量 $z$，而**测试时我们不知道专家动作 $y_i$**，只需先从先验采样 $z \sim p(z \mid x_i)$（通常直接取标准高斯 $\mathcal{N}(0, \mathbf{I})$），再由解码器 $y \sim p_\theta(y \mid x_i, z)$ 输出动作。比如面对障碍物绕左/绕右的多模态示范，单个网络就能优雅表达双峰分布。（注：[[03_Behavioral_Cloning_Part2]] 中提到的 ACT 策略正是典型的 Action-Chunking CVAE。）

### 3. Relationship to Diffusion Models & Flow Matching

如果你觉得 [[03_Behavioral_Cloning_Part2]] 的扩散模型（Diffusion）和流匹配（Flow Matching）与 VAE 是两套毫不相干的技术，Sergey 在 Slide 17 用一张图把它们彻底打通了：**扩散模型本质上就是一个多层级的隐变量模型（Hierarchical VAE）！**

![[assets/lec12/slide_17.png]]

对比条件 VAE 与扩散模型：
- **条件 VAE** 只有一层隐变量 $z \sim \mathcal{N}(0, \mathbf{I})$，一步映射到动作 $\mathbf{a} \sim p_\theta(\mathbf{a} \mid \mathbf{s}, z)$；
- **扩散模型** 则构造了一条长达 $K$ 步的隐变量链 $\mathbf{a}_{\Delta\tau : 1}$，其中**固定不训的前向加噪过程** $q(\mathbf{a}_{\Delta\tau:1} \mid \mathbf{a}_0)$ 充当“多层编码器”，**学习的反向去噪过程** $p_\theta(\mathbf{a}_{\tau - \Delta\tau} \mid \mathbf{s}, \mathbf{a}_\tau, \tau)$ 充当“多层解码器”。写出整个轨迹的 ELBO：

$$\log p_\theta(\mathbf{a}_0 \mid \mathbf{s}) \;\ge\; \mathbb{E}_{\mathbf{a}_{\Delta\tau:1} \sim q(\cdot \mid \mathbf{a}_0)}\!\left[\log p_\theta(\mathbf{a}_0 \mid \mathbf{s}, \mathbf{a}_{\Delta\tau:1})\right] - D_{\mathrm{KL}}\!\big(q(\mathbf{a}_{\Delta\tau:1} \mid \mathbf{a}_0) \,\|\, p_\theta(\mathbf{a}_{\Delta\tau:1} \mid \mathbf{s})\big)$$

（注：Slide 17 右下角特别提醒了记号约定——在 DDPM 扩散论文中，纯噪声通常记为 $\mathbf{a}_1$、干净数据记为 $\mathbf{a}_0$；而在 Lecture 3 的 Flow Matching 记号中，纯噪声记为 $\mathbf{a}_0$、干净数据记为 $\mathbf{a}_1$，方向恰好相反。）

### 4. State-Space Models (Latent World Models)

如果把整个时间序列的图像观测 $\mathbf{x} = (\mathbf{o}_1, \dots, \mathbf{o}_T)$ 放进 VAE，并赋予隐变量序列 $\mathbf{z} = (\mathbf{z}_1, \dots, \mathbf{z}_T)$ 物理动力学结构，就得到了用于部分可观测环境（POMDP）的**状态空间模型（State-Space Model）**：
- **先验（含可学习动力学）**：$p(\mathbf{z}) = p(\mathbf{z}_1)\prod_{t=1}^{T-1} p_\theta(\mathbf{z}_{t+1} \mid \mathbf{z}_t, \mathbf{a}_t)$，其中 $p(\mathbf{z}_1) = \mathcal{N}(0, \mathbf{I})$，隐状态转移 $p_\theta(\mathbf{z}_{t+1} \mid \mathbf{z}_t, \mathbf{a}_t)$ 是学出来的；
- **解码器（观测发射模型）**：$p_\theta(\mathbf{o} \mid \mathbf{z}) = \prod_{t=1}^T p_\theta(\mathbf{o}_t \mid \mathbf{z}_t)$；
- **编码器（滤波推断网络）**：$q_\phi(\mathbf{z} \mid \mathbf{o}) = \prod_{t=1}^T q_\phi(\mathbf{z}_t \mid \mathbf{o}_{1:t})$（在线执行时只看历史观测 $\mathbf{o}_{1:t}$）。

这套模型让我们把非马尔可夫的像素观测重新映射回马尔可夫的隐状态空间，后面 Model-Based RL（如 Dreamer 系列）会在此基础上大展身手。

## Control as Inference: Probabilistic Graphical Model of Decision Making

下半场迎来一个极其深刻的视角翻转。传统最优控制把决策写成一个确定性优化问题：$\mathbf{a}_{1:T} = \arg\max \sum_{t=1}^T r(\mathbf{s}_t, \mathbf{a}_t)$。但在现实世界里，人类和动物的行为并不是绝对确定、毫厘不差的——人们会犯错，而且**“小错常犯，大错极少”**：高回报轨迹出现概率最高，次优轨迹依然有非零概率，灾难性轨迹概率指数级衰减。

为什么要给这种“带噪声的最优行为”建一个概率图模型？Sergey 总结了三大动机：
1. **建模次优行为**：这是逆强化学习（IRL）从不完美人类示范中反推奖励函数的理论基石；
2. **用概率推断算法解控制与规划问题**：HMM、Kalman Filter、Belief Propagation、变分推断等全套图模型工具瞬间都可以直接拿来做控制；
3. **从第一性原理导出随机策略**：自然解释了为什么带熵的随机策略有利于探索（Exploration）和迁移学习（Transfer Learning）。

具体怎么建图？在标准 MDP 转移链 $\mathbf{s}_t, \mathbf{a}_t \to \mathbf{s}_{t+1}$ 之上，为每个时间步 $t$ 挂一个**二值最优性观测变量（binary optimality variable）** $\mathcal{O}_t \in \{0, 1\}$，规定时刻 $t$ 表现“最优”（$\mathcal{O}_t = 1$）的条件概率与奖励呈指数关系：

$$p(\mathcal{O}_t = 1 \mid \mathbf{s}_t, \mathbf{a}_t) = \exp\!\big(r(\mathbf{s}_t, \mathbf{a}_t)\big)$$

（注：为了保证 $0 < p(\mathcal{O}_t = 1 \mid \mathbf{s}_t, \mathbf{a}_t) \le 1$ 是合法概率，这里假定奖励有上界并整体平移使 $r(\mathbf{s}_t, \mathbf{a}_t) \le 0$——平移常数不改变最优策略；后续简记 $\mathcal{O}_t$ 表示事件 $\mathcal{O}_t = 1$。）

现在问一个关键问题：**如果我们观测到智能体在所有时间步 $1 \dots T$ 都处于最优状态（$\mathcal{O}_{1:T} = 1$），那么轨迹 $\tau = (\mathbf{s}_{1:T}, \mathbf{a}_{1:T})$ 的后验分布长什么样？**

$$p(\tau \mid \mathcal{O}_{1:T}) = \frac{p(\tau, \mathcal{O}_{1:T})}{p(\mathcal{O}_{1:T})} \propto p(\tau) \prod_{t=1}^T p(\mathcal{O}_t \mid \mathbf{s}_t, \mathbf{a}_t) = p(\tau) \exp\!\left(\sum_{t=1}^T r(\mathbf{s}_t, \mathbf{a}_t)\right)$$

其中 $p(\tau) = p(\mathbf{s}_1)\prod_{t=1}^{T-1} p(\mathbf{s}_{t+1} \mid \mathbf{s}_t, \mathbf{a}_t)\prod_{t=1}^T p(\mathbf{a}_t \mid \mathbf{s}_t)$ 是物理动力学与动作先验定义的无条件轨迹概率。结果一目了然：**物理上可行且总回报越高的轨迹，后验概率呈指数级越大！**

有了这张图，控制与规划立刻等价于计算三个经典的 HMM 风格推断量：
1. **后向消息（Backward messages）**：$\beta_t(\mathbf{s}_t, \mathbf{a}_t) = p(\mathcal{O}_{t:T} \mid \mathbf{s}_t, \mathbf{a}_t)$ 与 $\beta_t(\mathbf{s}_t) = p(\mathcal{O}_{t:T} \mid \mathbf{s}_t)$；
2. **最优策略（Policy）**：$\pi(\mathbf{a}_t \mid \mathbf{s}_t) = p(\mathbf{a}_t \mid \mathbf{s}_t, \mathcal{O}_{1:T})$；
3. **前向消息（Forward messages）**：$\alpha_t(\mathbf{s}_t) = p(\mathbf{s}_t \mid \mathcal{O}_{1:t-1})$。

## Backward Messages & Soft Value Iteration

后向消息 $\beta_t(\mathbf{s}_t, \mathbf{a}_t)$ 的含义是：给定当前处于 $\mathbf{s}_t$ 并采取动作 $\mathbf{a}_t$，从当前步 $t$ 一直到终点 $T$ 全程保持最优的概率。边界条件为 $\beta_T(\mathbf{s}_T, \mathbf{a}_T) = p(\mathcal{O}_T \mid \mathbf{s}_T, \mathbf{a}_T) = \exp(r(\mathbf{s}_T, \mathbf{a}_T))$。

下面从 $t = T-1$ 倒推到 $1$，做一步步严格边缘化展开。首先对下一时刻状态 $\mathbf{s}_{t+1}$ 积分，利用图模型的条件独立性（给定 $\mathbf{s}_{t+1}$，未来最优性 $\mathcal{O}_{t+1:T}$ 与当前 $(\mathbf{s}_t, \mathbf{a}_t)$ 独立；给定 $(\mathbf{s}_t, \mathbf{a}_t)$，$\mathcal{O}_t$ 与 $\mathbf{s}_{t+1}$ 独立）：

$$\begin{aligned}
\beta_t(\mathbf{s}_t, \mathbf{a}_t)
&= p(\mathcal{O}_{t:T} \mid \mathbf{s}_t, \mathbf{a}_t) \\
&= \int p(\mathcal{O}_{t:T}, \mathbf{s}_{t+1} \mid \mathbf{s}_t, \mathbf{a}_t)\, d\mathbf{s}_{t+1} \\
&= \int p(\mathcal{O}_{t+1:T} \mid \mathbf{s}_{t+1})\, p(\mathbf{s}_{t+1} \mid \mathbf{s}_t, \mathbf{a}_t)\, p(\mathcal{O}_t \mid \mathbf{s}_t, \mathbf{a}_t)\, d\mathbf{s}_{t+1} \\
&= p(\mathcal{O}_t \mid \mathbf{s}_t, \mathbf{a}_t)\, \mathbb{E}_{\mathbf{s}_{t+1} \sim p(\cdot \mid \mathbf{s}_t, \mathbf{a}_t)}\!\left[\beta_{t+1}(\mathbf{s}_{t+1})\right]
\end{aligned}$$

接着拆解 $\beta_t(\mathbf{s}_t) = p(\mathcal{O}_{t:T} \mid \mathbf{s}_t)$，对动作 $\mathbf{a}_t$ 做边缘化：

$$\beta_t(\mathbf{s}_t) = \int p(\mathcal{O}_{t:T} \mid \mathbf{s}_t, \mathbf{a}_t)\, p(\mathbf{a}_t \mid \mathbf{s}_t)\, d\mathbf{a}_t = \mathbb{E}_{\mathbf{a}_t \sim p(\mathbf{a}_t \mid \mathbf{s}_t)}\!\left[\beta_t(\mathbf{s}_t, \mathbf{a}_t)\right]$$

这里出现的 $p(\mathbf{a}_t \mid \mathbf{s}_t)$ 是未条件于最优性时的**动作先验（action prior）**，先暂时假设它是均匀分布（常数因子在归一化时消去）。现在施展一个神奇的变换——**对后向消息取对数**：

$$V_t(\mathbf{s}_t) \triangleq \log \beta_t(\mathbf{s}_t), \qquad Q_t(\mathbf{s}_t, \mathbf{a}_t) \triangleq \log \beta_t(\mathbf{s}_t, \mathbf{a}_t)$$

代回上面的两条概率递推式，立刻变出了令人震惊的方程：

$$\begin{aligned}
Q_t(\mathbf{s}_t, \mathbf{a}_t) &= r(\mathbf{s}_t, \mathbf{a}_t) + \log \mathbb{E}_{\mathbf{s}_{t+1} \sim p(\cdot \mid \mathbf{s}_t, \mathbf{a}_t)}\!\left[\exp\!\big(V_{t+1}(\mathbf{s}_{t+1})\big)\right] \\
V_t(\mathbf{s}_t) &= \log \int \exp\!\big(Q_t(\mathbf{s}_t, \mathbf{a}_t)\big)\, d\mathbf{a}_t
\end{aligned}$$

纯靠概率图模型里的消息传递，竟然直接长出了 **Value Iteration（值迭代）** 的骨架！而且有两个极其耐人寻味的差异：
1. **Soft Max 替代了 Hard Max**：$\log \int \exp(Q_t(\mathbf{s}_t, \mathbf{a}_t))\, d\mathbf{a}_t$ 正是 Log-Sum-Exp（即光滑的 $\operatorname{soft\,max}_{\mathbf{a}_t} Q_t(\mathbf{s}_t, \mathbf{a}_t)$）。当 $Q$ 值尺度很大（或温度很低）时，它无限逼近标准的 $\max_{\mathbf{a}_t} Q_t(\mathbf{s}_t, \mathbf{a}_t)$；
2. **随机动力学下出现了“乐观转移（Optimistic Transition）”**：在确定性转移下，$\log \mathbb{E}[\exp(V_{t+1})] = V_{t+1}(\mathbf{s}_{t+1})$，一切完美；但在**随机转移**下，由 Jensen 不等式有 $\log \mathbb{E}[\exp(V_{t+1})] \ge \mathbb{E}[V_{t+1}]$——它变成了风险偏好的乐观估计！这在控制里是一个严重隐患，下一讲 [[13_Control_as_Inference]] 我们将用变分推断彻底根治它。

### Folding Non-Uniform Action Priors into the Reward

刚才我们随手假设了动作先验 $p(\mathbf{a}_t \mid \mathbf{s}_t)$ 是均匀分布——如果它不是均匀的（比如在 LLM RL 里，我们有一个预训练好的参考策略 $\pi_{\text{ref}}(\mathbf{a}_t \mid \mathbf{s}_t)$ 当先验），公式会变复杂吗？把 $p(\mathbf{a}_t \mid \mathbf{s}_t)$ 留着取对数：

$$V_t(\mathbf{s}_t) = \log \int \exp\!\big(Q_t(\mathbf{s}_t, \mathbf{a}_t) + \log p(\mathbf{a}_t \mid \mathbf{s}_t)\big)\, d\mathbf{a}_t$$

定义增广 Q 函数 $\tilde{Q}_t(\mathbf{s}_t, \mathbf{a}_t) = r(\mathbf{s}_t, \mathbf{a}_t) + \log p(\mathbf{a}_t \mid \mathbf{s}_t) + \log \mathbb{E}[\exp(V_{t+1}(\mathbf{s}_{t+1}))]$，立刻等价于把 $\log p(\mathbf{a}_t \mid \mathbf{s}_t)$ **直接折进奖励函数里**（$\tilde{r} = r + \log p(\mathbf{a}_t \mid \mathbf{s}_t)$），然后照旧当成均匀先验处理！因此**假设均匀动作先验完全不失一般性**。（注：记住这个结论，它正是 [[14_LLM_RL]] 中 KL 正则化 RLHF 与参考模型约束的直接理论来源。）

## Policy Computation & Boltzmann Exploration

有了后向消息，怎么算出最优策略 $\pi(\mathbf{a}_t \mid \mathbf{s}_t) = p(\mathbf{a}_t \mid \mathbf{s}_t, \mathcal{O}_{1:T})$？在图模型中，一旦观测到当前状态 $\mathbf{s}_t$，过去的最优性 $\mathcal{O}_{1:t-1}$ 就与当前动作 $\mathbf{a}_t$ 条件独立（d-separation），因此只需条件于 $\mathcal{O}_{t:T}$。连续套用条件概率定义与贝叶斯公式：

$$\begin{aligned}
\pi(\mathbf{a}_t \mid \mathbf{s}_t)
&= p(\mathbf{a}_t \mid \mathbf{s}_t, \mathcal{O}_{1:T}) \\
&= p(\mathbf{a}_t \mid \mathbf{s}_t, \mathcal{O}_{t:T}) \\
&= \frac{p(\mathbf{a}_t, \mathbf{s}_t \mid \mathcal{O}_{t:T})}{p(\mathbf{s}_t \mid \mathcal{O}_{t:T})} \\
&= \frac{p(\mathcal{O}_{t:T} \mid \mathbf{s}_t, \mathbf{a}_t)\, p(\mathbf{a}_t, \mathbf{s}_t) / p(\mathcal{O}_{t:T})}{p(\mathcal{O}_{t:T} \mid \mathbf{s}_t)\, p(\mathbf{s}_t) / p(\mathcal{O}_{t:T})} \\
&= \frac{p(\mathcal{O}_{t:T} \mid \mathbf{s}_t, \mathbf{a}_t)}{p(\mathcal{O}_{t:T} \mid \mathbf{s}_t)} \cdot \frac{p(\mathbf{a}_t, \mathbf{s}_t)}{p(\mathbf{s}_t)} \\
&= \frac{\beta_t(\mathbf{s}_t, \mathbf{a}_t)}{\beta_t(\mathbf{s}_t)}\, p(\mathbf{a}_t \mid \mathbf{s}_t)
\end{aligned}$$

在均匀动作先验下，直接代回 $V_t(\mathbf{s}_t) = \log \beta_t(\mathbf{s}_t)$ 和 $Q_t(\mathbf{s}_t, \mathbf{a}_t) = \log \beta_t(\mathbf{s}_t, \mathbf{a}_t)$：

$$\pi(\mathbf{a}_t \mid \mathbf{s}_t) = \frac{\beta_t(\mathbf{s}_t, \mathbf{a}_t)}{\beta_t(\mathbf{s}_t)} = \exp\!\big(Q_t(\mathbf{s}_t, \mathbf{a}_t) - V_t(\mathbf{s}_t)\big) = \exp\!\big(A_t(\mathbf{s}_t, \mathbf{a}_t)\big)$$

（注：官方 `section-6.pdf` 第 7 页排版中曾误写成 $\exp(V_t - Q_t)$，以官方 `lec-12.pdf` Slide 32 为准，正确形式必为 $\exp(Q_t - V_t) = \exp(A_t)$，这样优势 $A_t$ 越大的动作概率越高，且对 $\mathbf{a}_t$ 积分恰好为 $\frac{\int \exp(Q_t)\,d\mathbf{a}_t}{\exp(V_t)} = 1$。）

如果在奖励上引入一个**温度系数（temperature）** $\alpha > 0$（即令 $p(\mathcal{O}_t \mid \mathbf{s}_t, \mathbf{a}_t) = \exp(\frac{1}{\alpha} r(\mathbf{s}_t, \mathbf{a}_t))$），策略就变成：

$$\pi(\mathbf{a}_t \mid \mathbf{s}_t) = \exp\!\left(\frac{1}{\alpha} A_t(\mathbf{s}_t, \mathbf{a}_t)\right)$$

这条公式非常漂亮：动作的优势越高，被选中的概率呈指数级越大；两个一样好的动作会以相同概率随机平分（random tie-breaking）；这与强化学习里经典的 **Boltzmann Exploration** 完全一致，且当温度 $\alpha \to 0$ 时平滑退化为确定性的贪心最优策略 $\arg\max_{\mathbf{a}} Q_t(\mathbf{s}_t, \mathbf{a}_t)$。

## Forward Messages & State Marginal Intersection

最后看**前向消息（Forward messages）** $\alpha_t(\mathbf{s}_t) = p(\mathbf{s}_t \mid \mathcal{O}_{1:t-1})$，它刻画的是：给定初始状态分布 $\alpha_1(\mathbf{s}_1) = p(\mathbf{s}_1)$，且前 $t-1$ 步都保持最优时，时刻 $t$ 到达状态 $\mathbf{s}_t$ 的概率。同样由边缘化与贝叶斯公式递推：

$$\begin{aligned}
\alpha_t(\mathbf{s}_t)
&= \int p(\mathbf{s}_t, \mathbf{s}_{t-1}, \mathbf{a}_{t-1} \mid \mathcal{O}_{1:t-1})\, d\mathbf{s}_{t-1}\, d\mathbf{a}_{t-1} \\
&= \int \underbrace{p(\mathbf{s}_t \mid \mathbf{s}_{t-1}, \mathbf{a}_{t-1}, \cancel{\mathcal{O}_{1:t-1}})}_{p(\mathbf{s}_t \mid \mathbf{s}_{t-1}, \mathbf{a}_{t-1})}\, p(\mathbf{a}_{t-1} \mid \mathbf{s}_{t-1}, \mathcal{O}_{t-1})\, p(\mathbf{s}_{t-1} \mid \mathcal{O}_{1:t-1})\, d\mathbf{s}_{t-1}\, d\mathbf{a}_{t-1}
\end{aligned}$$

把被积函数的后两项分别展开贝叶斯公式，中间项 $p(\mathcal{O}_{t-1} \mid \mathbf{s}_{t-1})$ 恰好分子分母完美约掉：

$$\begin{aligned}
p(\mathbf{a}_{t-1} \mid \mathbf{s}_{t-1}, \mathcal{O}_{t-1})\, p(\mathbf{s}_{t-1} \mid \mathcal{O}_{1:t-1})
&= \frac{p(\mathcal{O}_{t-1} \mid \mathbf{s}_{t-1}, \mathbf{a}_{t-1})\, p(\mathbf{a}_{t-1} \mid \mathbf{s}_{t-1})}{\cancel{p(\mathcal{O}_{t-1} \mid \mathbf{s}_{t-1})}} \cdot \frac{\cancel{p(\mathcal{O}_{t-1} \mid \mathbf{s}_{t-1})}\, p(\mathbf{s}_{t-1} \mid \mathcal{O}_{1:t-2})}{p(\mathcal{O}_{t-1} \mid \mathcal{O}_{1:t-2})} \\
&= \frac{\exp\!\big(r(\mathbf{s}_{t-1}, \mathbf{a}_{t-1})\big)\, p(\mathbf{a}_{t-1} \mid \mathbf{s}_{t-1})\, \alpha_{t-1}(\mathbf{s}_{t-1})}{p(\mathcal{O}_{t-1} \mid \mathcal{O}_{1:t-2})}
\end{aligned}$$

代回积分即得前向递推式（分母是与状态无关的归一化常数）。如果想知道全程最优条件下的状态边缘分布 $p(\mathbf{s}_t \mid \mathcal{O}_{1:T})$，只需把前向和后向消息相乘：

$$p(\mathbf{s}_t \mid \mathcal{O}_{1:T}) = \frac{p(\mathcal{O}_{t:T} \mid \mathbf{s}_t)\, p(\mathbf{s}_t, \mathcal{O}_{1:t-1})}{p(\mathcal{O}_{1:T})} \propto \beta_t(\mathbf{s}_t)\, \alpha_t(\mathbf{s}_t)$$

![[assets/lec12/slide_35.png]]

图上的几何直觉非常生动：蓝色锥形（前向消息 $\alpha_t$）表示从起点出发以高回报能到达的状态集合，黄色锥形（后向消息 $\beta_t$）表示未来有高概率抵达目标的状态集合，两者的交集恰好框出了最优轨迹经过的“走廊”（这正对应 Li & Todorov 2006 的经典平滑控制结果）。

到目前为止，精确概率推断在确定性环境里已经美得像诗一样；但在随机动力学环境里，那个刺眼的 $\log \mathbb{E}[\exp(V_{t+1})]$ 乐观转移问题依然悬而未决。下一讲 [[13_Control_as_Inference]] 我们将把 [[11_Variational_Inference]] 的变分推断直接套在这张控制图模型上——不仅一举消灭乐观偏差，还将直接推导出整个 **Maximum Entropy RL** 理论与 **Soft Actor-Critic (SAC)**，并顺势打开 **逆强化学习（IRL）与 GAIL** 的大门。
