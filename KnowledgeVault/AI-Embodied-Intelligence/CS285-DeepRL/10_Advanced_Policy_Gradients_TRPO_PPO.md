---
title: "Lecture 10: Advanced Policy Gradients (Trust Regions, Natural Policy Gradient, TRPO & PPO)"
course: "UC Berkeley CS 185/285: Deep Reinforcement Learning (Spring 2026)"
instructor: "Sergey Levine"
sources:
  - "Official Slides (Spring 2026): https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/slides/lec-10.pdf"
  - "Official Video (Spring 2026): https://www.youtube.com/watch?v=m7IU5KBS4sw"
  - "Official Discussion Section 5 (Spring 2026): https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/sections/section-5.pdf"
tags:
  - cs285
  - reinforcement-learning
  - trpo
  - ppo
  - natural-policy-gradient
  - fisher-information
---

# Lecture 10: Advanced Policy Gradients (TRPO & PPO)

Course Hub: [[00_CS285_Course_Overview]] · Prev: [[09_Off_Policy_Policy_Gradients]] · Next: [[11_Variational_Inference]]

上一讲我们通过 **Performance Difference Lemma** 证明了在 Off-Policy 代理目标里“用旧优势 $A^{\pi_\theta}$ 替代新优势 $A^{\pi_{\theta'}}$”是严格无误的：

$$J(\theta') - J(\theta) = \sum_{t=0}^{\infty} \mathbb{E}_{\mathbf{s}_t \sim p_{\theta'}(\mathbf{s}_t)}\!\left[\mathbb{E}_{\mathbf{a}_t \sim \pi_\theta(\cdot \mid \mathbf{s}_t)}\!\left[\frac{\pi_{\theta'}(\mathbf{a}_t \mid \mathbf{s}_t)}{\pi_\theta(\mathbf{a}_t \mid \mathbf{s}_t)}\,\gamma^t A^{\pi_\theta}(\mathbf{s}_t, \mathbf{a}_t)\right]\right]$$

全篇唯一剩下的悬念是第二刀：凭什么可以把外层的状态边缘分布 $\mathbf{s}_t \sim p_{\theta'}(\mathbf{s}_t)$ 直接替换成旧策略的 $\mathbf{s}_t \sim p_\theta(\mathbf{s}_t)$，转而优化代理目标

$$\bar{A}(\theta') = \sum_{t=0}^{\infty} \mathbb{E}_{\mathbf{s}_t \sim p_\theta(\mathbf{s}_t)}\!\left[\mathbb{E}_{\mathbf{a}_t \sim \pi_\theta(\cdot \mid \mathbf{s}_t)}\!\left[\frac{\pi_{\theta'}(\mathbf{a}_t \mid \mathbf{s}_t)}{\pi_\theta(\mathbf{a}_t \mid \mathbf{s}_t)}\,\gamma^t A^{\pi_\theta}(\mathbf{s}_t, \mathbf{a}_t)\right]\right]$$

这一讲彻底补完这块理论拼图：从 **Total Variation Divergence $\to$ Pinsker's Inequality $\to$ KL 信任域约束** 推导出严格的策略改进下界，再从两条不同的优化路径生出 **PPO-Penalty (KL)**、**Natural Policy Gradient / TRPO** 与 **PPO-Clip** 三大核心算法。

## Policy Improvement Lower Bound: From TV Divergence to KL Constraint

核心命题很直观：**只要新旧策略 $\pi_{\theta'}$ 与 $\pi_\theta$ 足够接近，它们诱导出的第 $t$ 步状态分布 $p_{\theta'}(\mathbf{s}_t)$ 与 $p_\theta(\mathbf{s}_t)$ 就不会偏离太远。** 下面按 TRPO 原论文（Schulman et al., 2015）与 `lec-10.pdf` / `section-5.pdf` 给出零跳步完整证明。

### Step 1: Bounding State Distribution Mismatch via Coupling Lemma

用 **Total Variation Divergence (TVD)** 衡量两个分布的距离：$D_{\mathrm{TV}}(p_X, p_Y) = \frac{1}{2}\sum_x |p_X(x) - p_Y(x)| \in [0, 1]$。假设对所有状态 $\mathbf{s}_t$，新旧策略满足

$$D_{\mathrm{TV}}\big(\pi_{\theta'}(\cdot \mid \mathbf{s}_t),\, \pi_\theta(\cdot \mid \mathbf{s}_t)\big) = \frac{1}{2}\sum_{\mathbf{a}_t}\big|\pi_{\theta'}(\mathbf{a}_t \mid \mathbf{s}_t) - \pi_\theta(\mathbf{a}_t \mid \mathbf{s}_t)\big| \le \epsilon$$

引入概率论里的经典**耦合引理（Coupling Lemma）**：若 $D_{\mathrm{TV}}(p_X, p_Y) \le \epsilon$，则必存在联合分布 $p(x, y)$，其边缘分布分别为 $p_X$ 和 $p_Y$，且满足 $P(x \neq y) \le \epsilon$（即 $P(x = y) \ge 1 - \epsilon$）。

把它套到 $\pi_{\theta'}$ 和 $\pi_\theta$ 上：在每一步决策中，我们可以把两个策略耦合在一起，使得 $\pi_{\theta'}$ 选出与 $\pi_\theta$ 不同动作（犯一次“分歧错误”）的概率至多为 $\epsilon$。于是走过 $t$ 步之后，新策略诱导的状态分布可以分解为“前 $t$ 步一次没分歧”与“至少分歧过一次”的混合分布：

$$p_{\theta'}(\mathbf{s}_t) = (1 - \epsilon)^t p_\theta(\mathbf{s}_t) + \big(1 - (1 - \epsilon)^t\big)\, p_{\mathrm{mistake}}(\mathbf{s}_t)$$

（注：如果你还记得 Lecture 2 模仿学习里的 DAgger / 分布偏移误差界，这个形式完全如出一辙！）

现在计算 $p_{\theta'}(\mathbf{s}_t)$ 与 $p_\theta(\mathbf{s}_t)$ 之间的 TVD（利用任意两分布的 TVD 不超过 $1$，即 $\frac{1}{2}\|p_{\mathrm{mistake}} - p_\theta\|_1 \le 1$，以及对 $\epsilon \in [0, 1]$ 恒成立的 **Bernoulli 不等式** $(1 - \epsilon)^t \ge 1 - \epsilon t$）：

$$\begin{aligned}
D_{\mathrm{TV}}\big(p_{\theta'}(\mathbf{s}_t),\, p_\theta(\mathbf{s}_t)\big)
&= \frac{1}{2}\sum_{\mathbf{s}_t} \big|p_{\theta'}(\mathbf{s}_t) - p_\theta(\mathbf{s}_t)\big| \\
&= \frac{1}{2}\sum_{\mathbf{s}_t} \big|(1-\epsilon)^t p_\theta(\mathbf{s}_t) + (1 - (1-\epsilon)^t)p_{\mathrm{mistake}}(\mathbf{s}_t) - p_\theta(\mathbf{s}_t)\big| \\
&= \big(1 - (1-\epsilon)^t\big)\cdot \underbrace{\frac{1}{2}\sum_{\mathbf{s}_t}\big|p_{\mathrm{mistake}}(\mathbf{s}_t) - p_\theta(\mathbf{s}_t)\big|}_{\le\, 1} \\
&\le 1 - (1-\epsilon)^t \le \epsilon t
\end{aligned}$$

两边乘以 $2$，得到状态分布的 $\ell_1$ 距离上界：

$$\sum_{\mathbf{s}_t} \big|p_{\theta'}(\mathbf{s}_t) - p_\theta(\mathbf{s}_t)\big| \le 2\epsilon t$$

（注：`section-5.pdf` 中直接把 $\ell_1$ 范数记作 TVD，最大值为 $2$，因此最终得到的 $\ell_1$ 上界同样是 $2\epsilon t$，两种记号在后续下界中完全一致。）

### Step 2: Lower-Bounding the True Policy Improvement $J(\theta') - J(\theta)$

对任意有界函数 $f(\mathbf{s}_t)$，对比它在 $p_{\theta'}(\mathbf{s}_t)$ 与 $p_\theta(\mathbf{s}_t)$ 下的期望：

$$\begin{aligned}
\mathbb{E}_{p_{\theta'}(\mathbf{s}_t)}[f(\mathbf{s}_t)]
&= \sum_{\mathbf{s}_t} p_\theta(\mathbf{s}_t) f(\mathbf{s}_t) + \sum_{\mathbf{s}_t}\big(p_{\theta'}(\mathbf{s}_t) - p_\theta(\mathbf{s}_t)\big) f(\mathbf{s}_t) \\
&\ge \mathbb{E}_{p_\theta(\mathbf{s}_t)}[f(\mathbf{s}_t)] - \sum_{\mathbf{s}_t}\big|p_{\theta'}(\mathbf{s}_t) - p_\theta(\mathbf{s}_t)\big|\cdot |f(\mathbf{s}_t)| \\
&\ge \mathbb{E}_{p_\theta(\mathbf{s}_t)}[f(\mathbf{s}_t)] - \left(\max_{\mathbf{s}_t} |f(\mathbf{s}_t)|\right)\sum_{\mathbf{s}_t}\big|p_{\theta'}(\mathbf{s}_t) - p_\theta(\mathbf{s}_t)\big| \\
&\ge \mathbb{E}_{p_\theta(\mathbf{s}_t)}[f(\mathbf{s}_t)] - 2\epsilon t\,\max_{\mathbf{s}_t}|f(\mathbf{s}_t)|
\end{aligned}$$

令 $f(\mathbf{s}_t) = \mathbb{E}_{\mathbf{a}_t \sim \pi_\theta(\cdot \mid \mathbf{s}_t)}\!\left[\frac{\pi_{\theta'}(\mathbf{a}_t \mid \mathbf{s}_t)}{\pi_\theta(\mathbf{a}_t \mid \mathbf{s}_t)} A^{\pi_\theta}(\mathbf{s}_t, \mathbf{a}_t)\right] = \mathbb{E}_{\mathbf{a}_t \sim \pi_{\theta'}(\cdot \mid \mathbf{s}_t)}[A^{\pi_\theta}(\mathbf{s}_t, \mathbf{a}_t)]$。它的绝对值上界是一个有限常数 $C$（有限步长下 $C = \mathcal{O}(H r_{\max})$，折扣无限步长下 $C = \mathcal{O}(\frac{r_{\max}}{1-\gamma})$）。代入 Performance Difference Lemma，立刻得到著名的**策略改进下界（Policy Improvement Lower Bound）**：

$$J(\theta') - J(\theta) \ge \underbrace{\sum_t \mathbb{E}_{\mathbf{s}_t \sim p_\theta(\mathbf{s}_t)}\!\left[\mathbb{E}_{\mathbf{a}_t \sim \pi_\theta(\cdot \mid \mathbf{s}_t)}\!\left[\frac{\pi_{\theta'}(\mathbf{a}_t \mid \mathbf{s}_t)}{\pi_\theta(\mathbf{a}_t \mid \mathbf{s}_t)}\,\gamma^t A^{\pi_\theta}(\mathbf{s}_t, \mathbf{a}_t)\right]\right]}_{\bar{A}(\theta')} - \sum_t 2\epsilon t\,\gamma^t C$$

只要 $\epsilon$ 足够小，误差惩罚项就很小——**在 TVD 邻域内最大化代理目标 $\bar{A}(\theta')$，就能保证真实目标 $J(\theta')$ 单调提升！** 这彻底合法化了上一讲忽略状态分布偏移的做法。

### Step 3: From TVD to KL Divergence via Pinsker's Inequality

TVD 包含绝对值、难以微分化简，也不易在连续高斯分布上解析计算。由信息论的 **Pinsker 不等式（Pinsker's Inequality）**：

$$D_{\mathrm{TV}}\big(\pi_{\theta'}(\cdot \mid \mathbf{s}_t),\, \pi_\theta(\cdot \mid \mathbf{s}_t)\big) \le \sqrt{\frac{1}{2}\, D_{\mathrm{KL}}\big(\pi_\theta(\cdot \mid \mathbf{s}_t)\,\|\,\pi_{\theta'}(\cdot \mid \mathbf{s}_t)\big)}$$

（注：Pinsker 不等式对正向 KL 和反向 KL 都成立。）因此只要约束 KL 散度，就自动约束了 TVD 上界！整个信任域策略优化问题正式写为：

$$\theta' \leftarrow \arg\max_{\theta'}\; \bar{A}(\theta') \qquad\text{subject to}\qquad D_{\mathrm{KL}}\big(\pi_\theta(\cdot \mid \mathbf{s}_t)\,\|\,\pi_{\theta'}(\cdot \mid \mathbf{s}_t)\big) \le \epsilon$$

顺带记清 KL 散度 $D_{\mathrm{KL}}(p \| q) = \mathbb{E}_{x \sim p}[\log p(x) - \log q(x)] \ge 0$ 的方向差异（`section-5.pdf` Section 2）：
- **Forward KL** $D_{\mathrm{KL}}(p \| q)$ 是 **mode-covering（覆盖模式）**：只要 $p(x) > 0$ 的地方 $q(x)$ 敢给极小概率，$\log q \to -\infty$ 就会爆出无穷大惩罚，逼着 $q$ 覆盖 $p$ 的所有支撑集；
- **Reverse KL** $D_{\mathrm{KL}}(q \| p)$ 是 **mode-seeking（寻峰模式）**：$q$ 绝不敢在 $p \approx 0$ 的地方放质量，于是倾向于锁死在 $p$ 的某一个主峰上。

而在上面我们用旧策略样本估计 $D_{\mathrm{KL}}(\pi_\theta \| \pi_{\theta'})$ 时，还会发现一个超级好用的性质：$\log \pi_\theta(\mathbf{a}_t^{(i)} \mid \mathbf{s}_t^{(i)})$ 根本不依赖优化变量 $\theta'$！所以**最小化 $D_{\mathrm{KL}}(\pi_\theta \| \pi_{\theta'})$ 等价于在旧策略样本上做最大似然 $\max_{\theta'} \sum \log \pi_{\theta'}(\mathbf{a}_t^{(i)} \mid \mathbf{s}_t^{(i)})$**，极其容易估计和求导！

## Enforcing the KL Constraint: Dual Gradient Descent & PPO-Penalty

如何实际求解上面的带约束优化问题？第一条路是直接写拉格朗日函数做**对偶梯度下降（Dual Gradient Descent）**：

$$\mathcal{L}(\theta', \beta) = \bar{A}(\theta') - \beta\Big(\bar{D}_{\mathrm{KL}}(\pi_\theta \| \pi_{\theta'}) - \epsilon\Big)$$

交替更新原始变量 $\theta'$ 和对偶乘子（惩罚系数）$\beta$：
1. **Primal Step**：固定 $\beta$，在同一批旧样本上对 $\mathcal{L}(\theta', \beta)$ 做 $K$ 步梯度上升更新 $\theta'$（不用求到完全收敛）；
2. **Dual Step**：检查新策略实际跑出的 KL 散度，自适应调整 $\beta \leftarrow \beta + \alpha\big(\bar{D}_{\mathrm{KL}}(\pi_\theta \| \pi_{\theta'}) - \epsilon\big)$——KL 超标就加大惩罚 $\beta$，KL 远小于 $\epsilon$ 就放松惩罚 $\beta$。

把 KL 展开并去掉与 $\theta'$ 无关的常数项，样本估计形式一目了然：

$$\mathcal{L}_{\mathrm{KL}}(\theta', \beta) \approx \sum_{i=1}^{N}\sum_{t=1}^{H} \left(\underbrace{\frac{\pi_{\theta'}(\mathbf{a}_t^{(i)} \mid \mathbf{s}_t^{(i)})}{\pi_\theta(\mathbf{a}_t^{(i)} \mid \mathbf{s}_t^{(i)})}\,\hat{A}^{\pi_\theta}(\mathbf{s}_t^{(i)}, \mathbf{a}_t^{(i)})}_{\text{IS surrogate objective}} + \underbrace{\beta \log \pi_{\theta'}(\mathbf{a}_t^{(i)} \mid \mathbf{s}_t^{(i)})}_{\text{penalty for drifting from data}}\right)$$

![[assets/lec10/slide_21.png]]

这就是 **PPO-Penalty（KL-Constrained PPO）**：既通过 IS 代理目标推着策略向高优势方向前进，又用自适应 KL 惩罚项把策略锚定在旧数据分布附近。

## Natural Policy Gradient & The Fisher Information Matrix

第二条路不再引入额外需要调参的对偶变量 $\beta$，而是直接对目标做**一阶线性展开**、对 KL 约束做**二阶泰勒展开**，直接解出局部最优步长和方向！

### Step 1: First-Order Expansion of Surrogate Objective

令 $\theta' = \theta + \delta$（$\delta$ 很小），将代理目标 $\bar{A}(\theta')$ 在 $\theta' = \theta$ 处做一阶泰勒展开：

$$\bar{A}(\theta + \delta) \approx \underbrace{\bar{A}(\theta)}_{=\,0} + \nabla_{\theta'}\bar{A}(\theta')\Big|_{\theta'=\theta}^\top \delta$$

求导并令 $\theta' = \theta$，重要性权重 $\frac{\pi_\theta}{\pi_\theta} = 1$ 精准消掉，得到的恰好就是**标准的策略梯度** $g = \nabla_\theta J(\theta)$：

$$\nabla_{\theta'}\bar{A}(\theta')\Big|_{\theta'=\theta} = \sum_t \mathbb{E}_{\mathbf{s}_t \sim p_\theta,\, \mathbf{a}_t \sim \pi_\theta}\!\left[\frac{\cancel{\pi_\theta(\mathbf{a}_t \mid \mathbf{s}_t)}}{\cancel{\pi_\theta(\mathbf{a}_t \mid \mathbf{s}_t)}}\,\nabla_\theta \log \pi_\theta(\mathbf{a}_t \mid \mathbf{s}_t)\,\gamma^t A^{\pi_\theta}(\mathbf{s}_t, \mathbf{a}_t)\right] = \nabla_\theta J(\theta) = g$$

### Step 2: Second-Order Expansion of KL Divergence $\to$ Fisher Information Matrix

为什么不能直接沿着 $g$ 走普通梯度上升 $\theta' = \theta + \alpha g$？因为普通梯度上升隐含求解的是**参数空间欧氏球约束**：$\max_\delta g^\top \delta \text{ s.t. } \|\delta\|_2^2 \le \epsilon$。参数空间里的欧氏距离完全依赖人为参数化方式，根本不等于策略分布的真实变化！

我们需要在 **KL 散度约束**下求解。下面零跳步对 $D_{\mathrm{KL}}(p_\theta \| p_{\theta+\delta})$ 在 $\delta = 0$ 处做二阶泰勒展开（官方 `section-5.pdf` Eq. 2–20）：

$$\begin{aligned}
D_{\mathrm{KL}}(p_\theta \| p_{\theta+\delta})
&= \mathbb{E}_{x \sim p_\theta}\!\left[\log p_\theta(x) - \log p_{\theta+\delta}(x)\right] \\
&\approx \mathbb{E}_{x \sim p_\theta}\!\left[\log p_\theta(x) - \left(\log p_\theta(x) + \delta^\top \nabla_\theta \log p_\theta(x) + \frac{1}{2}\delta^\top \nabla_\theta^2 \log p_\theta(x)\,\delta\right)\right] \\
&= -\delta^\top \underbrace{\mathbb{E}_{x \sim p_\theta}\!\left[\nabla_\theta \log p_\theta(x)\right]}_{=\,\int \nabla_\theta p_\theta(x)\,dx \,=\, \nabla_\theta 1 \,=\, 0} - \frac{1}{2}\,\delta^\top \mathbb{E}_{x \sim p_\theta}\!\left[\nabla_\theta^2 \log p_\theta(x)\right]\delta \\
&= -\frac{1}{2}\,\delta^\top \mathbb{E}_{x \sim p_\theta}\!\left[\nabla_\theta \left(\frac{\nabla_\theta p_\theta(x)}{p_\theta(x)}\right)\right]\delta
\end{aligned}$$

用商的求导法则展开中括号里的 Hessian 矩阵：

$$\nabla_\theta \left(\frac{\nabla_\theta p_\theta(x)}{p_\theta(x)}\right) = \frac{\nabla_\theta^2 p_\theta(x)}{p_\theta(x)} - \frac{\nabla_\theta p_\theta(x)\,\nabla_\theta p_\theta(x)^\top}{p_\theta(x)^2} = \frac{\nabla_\theta^2 p_\theta(x)}{p_\theta(x)} - \nabla_\theta \log p_\theta(x)\,\nabla_\theta \log p_\theta(x)^\top$$

代回期望中，第一项积分再次清零：

$$\mathbb{E}_{x \sim p_\theta}\!\left[\frac{\nabla_\theta^2 p_\theta(x)}{p_\theta(x)}\right] = \int \nabla_\theta^2 p_\theta(x)\, dx = \nabla_\theta^2 \int p_\theta(x)\, dx = \nabla_\theta^2 (1) = 0$$

于是负号相消，只剩下极其优美的正定二次型：

$$D_{\mathrm{KL}}(p_\theta \| p_{\theta+\delta}) \approx \frac{1}{2}\,\delta^\top \mathbf{F}(\theta)\,\delta, \qquad \mathbf{F}(\theta) = \mathbb{E}_{x \sim p_\theta}\!\left[\nabla_\theta \log p_\theta(x)\,\nabla_\theta \log p_\theta(x)^\top\right]$$

把上式按折扣状态访问分布 $d^{\pi_\theta}(\mathbf{s}) = (1-\gamma)\sum_{t=0}^\infty \gamma^t p_\theta(\mathbf{s}_t = \mathbf{s})$ 对状态取平均，就得到平均策略 KL 散度的二次近似与策略 **Fisher Information Matrix**：

$$\bar{D}_{\mathrm{KL}}(\theta, \theta+\delta) \approx \frac{1}{2}\,\delta^\top \mathbf{F}(\theta)\,\delta, \qquad \mathbf{F}(\theta) = \mathbb{E}_{\mathbf{s} \sim d^{\pi_\theta},\, \mathbf{a} \sim \pi_\theta(\cdot \mid \mathbf{s})}\!\left[\nabla_\theta \log \pi_\theta(\mathbf{a} \mid \mathbf{s})\,\nabla_\theta \log \pi_\theta(\mathbf{a} \mid \mathbf{s})^\top\right]$$

（注：无论是正向 KL 还是反向 KL，在 $\delta = 0$ 处的二阶泰勒展开完全相同，都是 $\frac{1}{2}\delta^\top \mathbf{F}(\theta)\delta$；而且 Fisher 矩阵只需用一阶对数概率梯度的外积即可采样估计，完全不需要算复杂的二阶导！）

### Step 3: Closed-Form Natural Policy Gradient & Geometry

联立线性目标与二次 KL 约束，得到标准的凸二次约束线性规划（假设 $\mathbf{F}(\theta)$ 可逆）：

$$\delta^\star = \arg\max_{\delta}\; g^\top \delta \qquad\text{subject to}\qquad \frac{1}{2}\,\delta^\top \mathbf{F}(\theta)\,\delta \le \epsilon$$

构造拉格朗日函数 $\mathcal{L}(\delta, \lambda) = g^\top \delta - \lambda\big(\frac{1}{2}\delta^\top \mathbf{F}\delta - \epsilon\big)$，对 $\delta$ 求导令为零：

$$\nabla_\delta \mathcal{L}(\delta, \lambda) = g - \lambda \mathbf{F}\delta = 0 \quad\Longrightarrow\quad \delta = \frac{1}{\lambda}\,\mathbf{F}^{-1} g$$

当 $g \neq 0$ 时最优解必落在约束边界上，代入 $\frac{1}{2}\delta^\top \mathbf{F}\delta = \epsilon$ 解出 $\lambda$：

$$\frac{1}{2\lambda^2}\, g^\top \mathbf{F}^{-1} \mathbf{F} \mathbf{F}^{-1} g = \frac{1}{2\lambda^2}\, g^\top \mathbf{F}^{-1} g = \epsilon \quad\Longrightarrow\quad \lambda = \sqrt{\frac{g^\top \mathbf{F}^{-1} g}{2\epsilon}}$$

回代即得 **Natural Policy Gradient（自然策略梯度）** 的精确更新方向与解析步长：

$$\delta^\star = \underbrace{\sqrt{\frac{2\epsilon}{g^\top \mathbf{F}(\theta)^{-1} g}}}_{\alpha}\;\underbrace{\mathbf{F}(\theta)^{-1} g}_{\tilde{\nabla}_\theta J(\theta)}$$

![[assets/lec10/slide_28.png]]

从几何上看，普通梯度上升是在欧氏正圆内找最高点，而自然梯度是在 Fisher 矩阵定义的**椭球（分布空间里的“正圆”）**内找最高点：对策略分布影响剧烈的敏感参数方向（$\mathbf{F}$ 特征值大）会被 $\mathbf{F}^{-1}$ 自动压小步长，不敏感的方向（$\mathbf{F}$ 特征值小）则会放宽步长。

看 Peters & Schaal (2008) 的经典一维高斯控制实验（$\pi_{k,\sigma}(a\mid s) = \mathcal{N}(ks, \sigma^2)$）：因为 $\sigma$ 方向梯度尺度 $\propto 1/\sigma^3$ 远大于增益 $k$ 方向，普通策略梯度的向量场几乎全指向垂直压缩 $\sigma$（迅速锁死探索、在峡谷壁之间疯狂震荡），而 **Natural Policy Gradient** 乘上 $\mathbf{F}^{-1}$ 后立刻消除了病态条件，箭头干净利落地直指全局最优解！

![[assets/lec10/slide_29.png]]

## TRPO: Conjugate Gradient, Hessian-Vector Products & Line Search

理论上的自然梯度 $\delta^\star = \sqrt{\frac{2\epsilon}{g^\top \mathbf{F}^{-1} g}}\,\mathbf{F}^{-1} g$ 极其优雅，但放进深度神经网络立刻撞上一堵算力墙：若策略网络有 $d = 10^6$ 个参数，显式构建 Fisher 矩阵 $\mathbf{F} \in \mathbb{R}^{d \times d}$ 需要 $O(d^2)$ 显存（数 TB！），求逆更需要 $O(d^3)$ 算力。

**TRPO（Trust Region Policy Optimization, Schulman et al., 2015）** 用三个极其精妙的数值优化组件，在 $O(d)$ 复杂度内实现了深度神经网络版本的自然策略梯度：

1. **共轭梯度法（Conjugate Gradient, CG）**：根本不显式构造或求逆 $\mathbf{F}$，而是求解线性方程组 $(\mathbf{F} + \eta \mathbf{I}) x = g$（加极小阻尼项 $\eta \mathbf{I}$ 保证数值正定可逆）。CG 通常只需 $10 \sim 20$ 次迭代就能高精度逼近 $x \approx \mathbf{F}^{-1} g$，且每次迭代**只需要计算一次矩阵-向量积 $\mathbf{F} v$**；
2. **Fisher-Vector / Hessian-Vector Product (HVP, Pearlmutter's Trick)**：因为 $\mathbf{F} = \nabla_{\theta'}^2 \bar{D}_{\mathrm{KL}}(\pi_\theta \| \pi_{\theta'})\big|_{\theta'=\theta}$，对任意向量 $v \in \mathbb{R}^d$，只需做两次廉价的自动微分反向传播就能精确算出 $\mathbf{F} v$，内存严格 $O(d)$：
   $$\mathbf{F} v = \nabla_{\theta'}\!\Big(\big(\nabla_{\theta'} \bar{D}_{\mathrm{KL}}(\pi_\theta \| \pi_{\theta'})\big)^\top v\Big)\Big|_{\theta'=\theta}$$
3. **回溯线搜索（Backtracking Line Search）**：求得方向 $x \approx \mathbf{F}^{-1} g$ 和理论满步长 $\Delta = \sqrt{\frac{2\epsilon}{x^\top \mathbf{F} x}}\, x$ 后，由于一阶目标展开和二阶 KL 展开只是局部近似，直接迈满步未必满足真实的非线性 KL 约束或真的提升了代理目标。因此 TRPO 依次尝试衰减步长 $\theta' = \theta + \alpha^j \Delta$（$\alpha \in (0, 1)$，如 $0.5$，$j = 0, 1, 2, \dots$），直到**同时满足**：
   - 真实的非线性代理目标严格提升：$\bar{A}(\theta') > 0$；
   - 真实的经验 KL 散度未超标：$\bar{D}_{\mathrm{KL}}(\pi_\theta \| \pi_{\theta'}) \le \epsilon$。

## PPO-Penalty vs. PPO-Clip: Mechanics & Practical Trade-offs

虽然 TRPO 理论最严谨、步长极其稳定，但实现复杂（CG + 二阶自动微分 HVP + 线搜索），且不兼容 Actor-Critic 共享参数网络、也难以直接接入 Adam 或分布式异步架构。**PPO（Proximal Policy Optimization, Schulman et al., 2017）** 用纯一阶 SGD 实现了接近甚至超越 TRPO 的效果，分两大变体：

- **PPO-Penalty（KL 惩罚版）**：直接优化带自适应系数 $\beta$ 的拉格朗日目标 $\mathcal{L}_{\mathrm{KL}}(\theta', \beta)$，需要额外维护对偶更新逻辑；
- **PPO-Clip（裁剪版，现代工程与 LLM RL 的绝对霸主）**：彻底删掉 KL 惩罚项与 $\beta$，只定义单步概率比 $r_t(\theta') = \frac{\pi_{\theta'}(\mathbf{a}_t \mid \mathbf{s}_t)}{\pi_\theta(\mathbf{a}_t \mid \mathbf{s}_t)}$，最大化上一讲导出的悲观裁剪目标：
  $$\mathcal{L}_{\mathrm{CLIP}}(\theta') = \mathbb{E}_{\tau \sim p_\theta}\!\left[\sum_{t=0}^{H-1} \min\!\Big(r_t(\theta')\hat{A}_t^{\pi_\theta},\; \operatorname{clip}\big(r_t(\theta'),\, 1-\epsilon_{\mathrm{clip}},\, 1+\epsilon_{\mathrm{clip}}\big)\hat{A}_t^{\pi_\theta}\Big)\right]$$

完整回顾 **PPO-Clip 的裁剪力学（Clipping Mechanics）**：
- **初始化第一步（$\theta' = \theta$）**：此时 $r_t(\theta') = 1$，裁剪区间 $[1-\epsilon_{\mathrm{clip}}, 1+\epsilon_{\mathrm{clip}}]$ 完全未触发，梯度与精确 On-Policy 策略梯度完全一致；
- **好动作（$\hat{A}_t > 0$）**：梯度上升鼓励增大 $r_t(\theta')$。一旦 $r_t(\theta') > 1 + \epsilon_{\mathrm{clip}}$，$\min$ 选中常数上界 $(1+\epsilon_{\mathrm{clip}})\hat{A}_t$，梯度立刻清零，**停止继续把概率比往区间外推**；但如果其他样本把 $r_t$ 误压到 $1-\epsilon_{\mathrm{clip}}$ 以下，$\min$ 选中未截断项 $r_t \hat{A}_t$，依然会狠狠施加拉回惩罚；
- **坏动作（$\hat{A}_t < 0$）**：梯度上升鼓励压低 $r_t(\theta')$。一旦 $r_t(\theta') < 1 - \epsilon_{\mathrm{clip}}$，$\min$ 选中常数 $(1-\epsilon_{\mathrm{clip}})\hat{A}_t$，梯度归零，不再过度压低；若 $r_t$ 朝错误方向涨破 $1+\epsilon_{\mathrm{clip}}$，$\min$ 依然选中更负的未截断项 $r_t \hat{A}_t$，持续惩罚错误漂移。

训练时（`section-5.pdf` Algorithm 3），冻结旧策略 $\pi_\theta$ 和用 GAE 算好的优势 $\hat{A}_{i,t}^{\pi_\theta}$，把采到的整批轨迹随机打乱切成若干 mini-batch，做 $K$ 个 epoch 的 Adam 梯度上升，再丢掉旧数据重新采样。

（注：这里有一个官方 `section-5.pdf` 重点强调的微妙认知——**PPO-Clip 并不是对所有比率的硬约束！** 因为裁剪只是“撤掉继续往外走的奖励”，并不会主动把比率拉回区间内；更新共享神经网络参数去优化其他样本时，照样可能把某些样本的 $r_t$ 挤出 $[1-\epsilon_{\mathrm{clip}}, 1+\epsilon_{\mathrm{clip}}]$，而且裁剪只看采到的动作、不直接约束整个策略分布的 KL 散度。因此工业界高质量 PPO 实现往往会额外监控整批样本的经验 KL 散度，一旦超阈值就触发 **KL Early Stopping** 提前结束当前 $K$ 个 epoch！）

最后把这三种信任域策略梯度方法放进一张对照表，看清它们的本质区别——Sergey 在 Lecture 10 总结得一针见血：**TRPO 是在精确二阶曲率下迈“一大步”，而 PPO 是用廉价一阶梯度在信任域护栏内迈“许多小步”。**

| Algorithm | Trust Region Mechanism | Optimization Type | Pros | Cons |
| :--- | :--- | :--- | :--- | :--- |
| **TRPO** | 硬约束 $\bar{D}_{\mathrm{KL}} \le \epsilon$（二阶 Fisher 椭球 + 线搜索） | 二阶近似（CG + HVP），每批数据迈 **1 大步** | 理论单调改进保障最强、对步长极不敏感 | 实现复杂，不兼容共享网络与标准 Adam，大规模扩展性差 |
| **PPO-Penalty** | 拉格朗日软惩罚 $-\beta(\bar{D}_{\mathrm{KL}} - \epsilon)$ | 一阶 SGD / Adam，每批数据迈 **$K$ 小步** | 直接对应 KL 理论下界，易于理解 | 需要维护自适应 $\beta$ 调度，实测效果略逊于 PPO-Clip |
| **PPO-Clip** | 概率比悲观裁剪 $\min(r\hat{A}, \operatorname{clip}(r)\hat{A})$ | 一阶 SGD / Adam，每批数据迈 **$K$ 小步** | 代码极简、兼容共享网络/大规模并行与 LLM RL，实战效果极强 | 属于启发式近似而非严格硬约束，常需搭配 GAE、优势标准化、熵正则与 KL early stopping |

至此，无模型强化学习（Model-Free RL）的两大核心主脉——**Policy Gradients / Actor-Critic / TRPO / PPO** 与 **Value-Based / DQN / DDPG / SAC**——已经全部打通。接下来我们把视角拉升到更深层的概率推断视角：下一讲 [[11_Variational_Inference]] 将引入变分推断，为最大熵控制（Control as Inference）、探索与潜变量世界模型奠定数学基础。
