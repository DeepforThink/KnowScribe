---
title: "Lecture 20: Reinforcement Learning Theory"
course: "UC Berkeley CS 185/285: Deep Reinforcement Learning (Spring 2026)"
instructor: "Sergey Levine"
sources:
  - "Official Slides (Spring 2026): https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/slides/lec-20.pdf"
  - "Official Video (Spring 2026): https://www.youtube.com/watch?v=Z0X7SKKE2VI"
  - "Reference Textbook: Agarwal, Jiang, Kakade & Sun, Reinforcement Learning: Theory and Algorithms (https://rltheorybook.github.io)"
tags:
  - cs285
  - reinforcement-learning
  - rl-theory
  - contraction-mapping
  - sample-complexity
  - fitted-q-iteration
---

# Lecture 20: Reinforcement Learning Theory

Course Hub: [[00_CS285_Course_Overview]] · Prev: [[19_Exploration]] · Next: [[21_Midterm_Review_Part1]]

讲强化学习理论之前，Sergey 先泼了一盆极其清醒的冷水：**如果有人声称他的深度 RL 算法有“可证明的保证（provable guarantees）”，千万别太当真。** 在真实深度 RL 中，连收敛性都往往没有保证，理论推导不得不引入相当强的简化假设（比如有限表格 MDP、神谕采样器、无穷范数有界等）。

那我们为什么还要学 RL 理论？目的不是为了给实际算法开“包治百病”的保单，而是为了**用精确的理论，提炼出能指导直觉的定性规律（imprecise qualitative conclusions）**——比如：折扣因子 $\gamma$ 调大一倍，误差会膨胀多少？想把估值误差压低一半，样本量是要翻 2 倍还是 4 倍？近似误差和采样误差分别怎么在 Bellman Backup 里越滚越大？

## Core Questions & Linear Algebra Identities

RL 理论最常追问两类定量指标：
1. **样本复杂度 / PAC-style 界（Sample Complexity）**：给算法 $N$ 个样本、迭代 $k$ 步，学出来的 $\hat{Q}_k$ 离最优 $Q^\star$ 有多近（$\|\hat{Q}_k - Q^\star\| \le \epsilon$），以及它诱导出的贪心策略的**真实价值** $Q^{\pi_k}$ 离 $Q^\star$ 有多近（$\|Q^{\pi_k} - Q^\star\| \le \epsilon$，注意两者不是一回事！）——只要 $N \ge f(\epsilon, \delta)$，就能以至少 $1-\delta$ 的概率保证误差不超过 $\epsilon$；
2. **在线探索遗憾界（Regret Bound）**：把上一讲的探索也算进来，在 $T$ 步在线交互后的累计遗憾满足类似 $\mathrm{Reg}(T) \le \mathcal{O}\!\left(\sqrt{T \cdot N \cdot \log\frac{NT}{\delta}}\right) + \delta T$ 的上界。

因为最坏情况下的探索分析极其复杂，这一讲采用 RL 理论中的经典策略——**把探索抽象剥离出去（abstract away exploration）**，假设我们有一个“神谕采样器”能直接采样任意 $(s, a)$，专注分析纯粹的**学习与误差传播（learning & error propagation）**。

先把表格型 MDP 下的策略评估写成矩阵-向量形式（这是后面所有证明的万能工具箱）。把 $Q^\pi, r$ 看作长度 $|S||A|$ 的列向量，$V^\pi$ 看作长度 $|S|$ 的列向量，转移矩阵 $P \in \mathbb{R}^{|S||A| \times |S|}$ 满足 $P_{(s,a), s'} = P(s'\mid s,a)$，策略矩阵 $\Pi \in \mathbb{R}^{|S| \times |S||A|}$ 满足 $V^\pi = \Pi Q^\pi$，于是定义状态-动作转移方阵 $P^\pi = P\Pi \in \mathbb{R}^{|S||A| \times |S||A|}$（即 $P^\pi(s', a' \mid s, a) = \pi(a' \mid s') P(s' \mid s, a)$）：

$$Q^\pi = r + \gamma P V^\pi = r + \gamma P^\pi Q^\pi \quad\Longrightarrow\quad (I - \gamma P^\pi) Q^\pi = r \quad\Longrightarrow\quad Q^\pi = (I - \gamma P^\pi)^{-1} r$$

![[assets/lec20/slide_06.png]]

这个闭式解说明**固定策略的策略评估本质上是一个线性算子**！而算子 $(I - \gamma P^\pi)^{-1} = \sum_{t=0}^\infty \gamma^t (P^\pi)^t$ 的“大小”由几何级数 $\sum_{t=0}^\infty \gamma^t = \frac{1}{1-\gamma}$ 决定——在无限步长折扣 MDP 中，$\frac{1}{1-\gamma}$ 就扮演着**有效步长（effective horizon）**的角色（类比有限步长里的 $H$）。

## Warmup: Contraction Mapping & Convergence of Value Iteration

先拿最基础的表格型 **Value Iteration** 热身：每步施加 **Bellman 最优算子（Bellman optimality operator）** $T$：

$$TV(s) = \max_a \left[r(s, a) + \gamma \sum_{s'} P(s' \mid s, a) V(s')\right]$$

我们要证明 $T$ 是 $\ell_\infty$ 范数（最大范数 $\|V\|_\infty = \max_s |V(s)|$）下的 **$\gamma$-压缩映射（$\gamma$-contraction）**。利用一个极其好用的基础不等式 $\left|\max_x f(x) - \max_x g(x)\right| \le \max_x |f(x) - g(x)|$，对任意两个价值函数 $V, U$ 以及取到最大误差的那个状态 $s$：

$$\begin{aligned}
\|TV - TU\|_\infty &= |TV(s) - TU(s)| \\
&= \left|\max_a \left[r(s,a) + \gamma \sum_{s'} P(s' \mid s, a) V(s')\right] - \max_a \left[r(s,a) + \gamma \sum_{s'} P(s' \mid s, a) U(s')\right]\right| \\
&\le \max_a \left|r(s,a) + \gamma \sum_{s'} P(s' \mid s, a) V(s') - r(s,a) - \gamma \sum_{s'} P(s' \mid s, a) U(s')\right| \\
&= \gamma \max_a \left|\sum_{s'} P(s' \mid s, a)\big(V(s') - U(s')\big)\right| \\
&\le \gamma \max_{s'} |V(s') - U(s')| = \gamma \|V - U\|_\infty
\end{aligned}$$

（注：倒数第二步用到了转移概率非负且求和为 $1$，所以加权平均的绝对值绝不超过最大分量的绝对值。）

由 **Banach Fixed-Point Theorem（巴拿赫不动点定理）**，完备度量空间上的 $\gamma$-压缩映射（$\gamma \in [0, 1)$）存在唯一不动点 $V^\star$ 满足 $TV^\star = V^\star$，且从任意初值 $V$ 出发反复迭代都会以指数速度收敛到 $V^\star$：

$$\|TV - V^\star\|_\infty = \|TV - TV^\star\|_\infty \le \gamma \|V - V^\star\|_\infty \quad\Longrightarrow\quad \|T^k V - V^\star\|_\infty \le \gamma^k \|V - V^\star\|_\infty \xrightarrow{k \to \infty} 0$$

## Sample Complexity Without Exploration (Model-Based Analysis)

现在进入实战化的核心问题：环境转移概率 $P(s' \mid s, a)$ 未知，我们只能靠采样估计。假设有 **Oracle Exploration（生成模型）**：对每一个 $(s, a)$ 独立采样 $N$ 次下一状态 $s' \sim P(\cdot \mid s, a)$，构造经验转移模型：

$$\hat{P}(s' \mid s, a) = \frac{\#(s, a, s')}{N}$$

然后完全在经验模型 $\hat{P}$ 上算出 $\hat{Q}^\pi$、最优 $\hat{Q}^\star$ 以及对应的贪心策略 $\hat{\pi}^\star$。我们要依次回答三个问题（全部用最坏情况的 $\|\cdot\|_\infty$ 衡量）：
1. 固定策略的估值误差 $\|Q^\pi - \hat{Q}^\pi\|_\infty$ 有多大？
2. 经验模型下的最优价值函数离真实最优 $\|Q^\star - \hat{Q}^\star\|_\infty$ 有多远？
3. 把经验模型里学出来的贪心策略 $\hat{\pi}^\star$ 放到**真实环境**里跑，次优差距 $\|Q^\star - Q^{\hat{\pi}^\star}\|_\infty$ 有多大？

### 1. Concentration Inequalities

要连接“样本数 $N$”与“函数估计误差 $\epsilon$”，必须祭出概率论的**集中不等式（Concentration Inequalities）**：

- **Hoeffding 不等式（连续/有界标量随机变量）**：若 $X_1, \dots, X_n$ 独立同分布、均值 $\mu$ 且 $X_i \in [b_-, b_+]$，则样本均值 $\bar{X}_n$ 偏离 $\mu$ 超过 $\epsilon$ 的双边概率满足：

$$\Pr\!\left(|\bar{X}_n - \mu| \ge \epsilon\right) \le 2 e^{-2n\epsilon^2 / (b_+ - b_-)^2}$$

令右侧等于失败概率 $\delta$ 并反解，立刻得到两条最重要的经验法则：

$$\epsilon \le \frac{b_+ - b_-}{\sqrt{2n}}\sqrt{\log\frac{2}{\delta}} \quad\Longleftrightarrow\quad n \ge \frac{(b_+ - b_-)^2}{2\epsilon^2}\log\frac{2}{\delta}$$

也就是说，**估值误差 $\epsilon$ 按 $\frac{1}{\sqrt{n}}$ 缩减；想让误差减半，样本量必须翻 4 倍！**

- **离散分布的 $\ell_1$ 集中界（Proposition A.8）**：对于取值于 $\{1, \dots, d\}$ 的离散分布向量 $\vec{q}$ 及其 $N$ 样本经验估计 $\hat{q}$，有 $\Pr\!\left(\|\hat{q} - \vec{q}\|_1 \ge \sqrt{d}(1/\sqrt{N} + \epsilon)\right) \le e^{-N\epsilon^2}$。令 $d = |S|$ 并代回，以至少 $1-\delta$ 的概率成立：

$$\left\|\hat{P}(\cdot \mid s, a) - P(\cdot \mid s, a)\right\|_1 \le \sqrt{\frac{|S|}{N}} + \sqrt{\frac{|S|\log(1/\delta)}{N}} \le c\sqrt{\frac{|S|\log(1/\delta)}{N}}$$

### 2. The Simulation Lemma & Resolvent Norm Bound

拿到模型误差 $\|\hat{P} - P\|_1$ 后，怎么把它翻译成价值函数误差 $\|Q^\pi - \hat{Q}^\pi\|_\infty$？核心桥梁是 RL 理论里鼎鼎大名的 **Simulation Lemma**。利用 $Q^\pi = (I - \gamma P^\pi)^{-1} r$ 和 $\hat{Q}^\pi = (I - \gamma \hat{P}^\pi)^{-1} r$（从而 $r = (I - \gamma P^\pi)Q^\pi$）：

$$\begin{aligned}
Q^\pi - \hat{Q}^\pi &= Q^\pi - (I - \gamma \hat{P}^\pi)^{-1} r \\
&= (I - \gamma \hat{P}^\pi)^{-1}(I - \gamma \hat{P}^\pi) Q^\pi - (I - \gamma \hat{P}^\pi)^{-1}(I - \gamma P^\pi) Q^\pi \\
&= (I - \gamma \hat{P}^\pi)^{-1}\Big((I - \gamma \hat{P}^\pi) - (I - \gamma P^\pi)\Big) Q^\pi \\
&= \gamma (I - \gamma \hat{P}^\pi)^{-1}(P^\pi - \hat{P}^\pi) Q^\pi \\
&= \gamma (I - \gamma \hat{P}^\pi)^{-1}(P - \hat{P})\Pi Q^\pi \\
&= \gamma \underbrace{(I - \gamma \hat{P}^\pi)^{-1}}_{\text{evaluation operator}} \underbrace{(P - \hat{P})}_{\text{model error}} \underbrace{V^\pi}_{\text{true value}}
\end{aligned}$$

再补一个引理界定左侧评估算子的无穷范数：对任意向量 $v \in \mathbb{R}^{|S||A|}$，令 $w = (I - \gamma P^\pi)^{-1} v$（即 $v = (I - \gamma P^\pi)w$），利用反三角不等式与随机矩阵性质 $\|P^\pi w\|_\infty \le \|w\|_\infty$：

$$\|v\|_\infty = \|w - \gamma P^\pi w\|_\infty \ge \|w\|_\infty - \gamma \|P^\pi w\|_\infty \ge (1 - \gamma)\|w\|_\infty \quad\Longrightarrow\quad \left\|(I - \gamma P^\pi)^{-1} v\right\|_\infty \le \frac{\|v\|_\infty}{1 - \gamma}$$

直觉非常直观：把任意向量 $v$ 当成“伪奖励”做一次无限步长折扣评估，结果绝对不会超过原始幅值的 $\frac{1}{1-\gamma}$ 倍。

### 3. Putting It Together: Quadratic Horizon Error & Policy Suboptimality

把 Simulation Lemma、评估算子界、Hölder 不等式（$|(p - \hat{p})^\top V^\pi| \le \|p - \hat{p}\|_1 \|V^\pi\|_\infty$）以及 $\|V^\pi\|_\infty \le \frac{R_{\max}}{1-\gamma}$（设 $R_{\max} = 1$）串成一气：

$$\begin{aligned}
\|Q^\pi - \hat{Q}^\pi\|_\infty &= \left\|\gamma (I - \gamma \hat{P}^\pi)^{-1}(P - \hat{P}) V^\pi\right\|_\infty \\
&\le \frac{\gamma}{1 - \gamma} \|(P - \hat{P}) V^\pi\|_\infty \\
&\le \frac{\gamma}{1 - \gamma} \left(\max_{s,a} \|P(\cdot \mid s, a) - \hat{P}(\cdot \mid s, a)\|_1\right) \|V^\pi\|_\infty \\
&\le \frac{\gamma}{(1 - \gamma)^2} \left(\max_{s,a} \|P(\cdot \mid s, a) - \hat{P}(\cdot \mid s, a)\|_1\right) \\
&\le \frac{\gamma}{(1 - \gamma)^2}\, c_2 \sqrt{\frac{|S|\log(1/\delta)}{N}}
\end{aligned}$$

![[assets/lec20/slide_18.png]]

（注：要让上述不等式对**所有** $|S||A|$ 个状态-动作对同时成立，技术上必须施加 **Union Bound**，把 $\delta$ 替换成 $\delta / (|S||A|)$，也就是对数项里多出一个 $\log(|S||A|/\delta)$。）

这个简洁的公式直接揭示了两个核心定性结论：
- **误差随有效步长呈二次方增长** $\propto \frac{1}{(1-\gamma)^2}$：一个 $\frac{1}{1-\gamma}$ 来自 $V^\pi$ 本身的量级，另一个 $\frac{1}{1-\gamma}$ 来自多步 Backup 里每一步都会叠加一次模型误差！
- **样本量按 $N^{-1/2}$ 压低误差**，也就是说达到精度 $\epsilon$ 需要的每 $(s,a)$ 样本数按 $\mathcal{O}\!\left(\frac{|S|}{(1-\gamma)^4 \epsilon^2}\right)$ 增长。

更妙的是，一旦对任意策略 $\pi$ 都有一致界 $\|Q^\pi - \hat{Q}^\pi\|_\infty \le \epsilon$，后面两个问题几乎一秒出答案：
- **最优价值误差**：利用 $|\sup_\pi f(\pi) - \sup_\pi g(\pi)| \le \sup_\pi |f(\pi) - g(\pi)|$，立得

$$\|Q^\star - \hat{Q}^\star\|_\infty = \left\|\sup_\pi Q^\pi - \sup_\pi \hat{Q}^\pi\right\|_\infty \le \sup_\pi \|Q^\pi - \hat{Q}^\pi\|_\infty \le \epsilon$$

- **贪心策略在真实环境中的次优差距**：记 $\hat{\pi}^\star$ 为 $\hat{Q}^\star$ 的贪心策略（故 $\hat{Q}^{\hat{\pi}^\star} = \hat{Q}^\star$），加减同一策略的估计值 $\hat{Q}^{\hat{\pi}^\star}$ 并用三角不等式：

$$\|Q^\star - Q^{\hat{\pi}^\star}\|_\infty = \left\|(Q^\star - \hat{Q}^\star) + (\hat{Q}^{\hat{\pi}^\star} - Q^{\hat{\pi}^\star})\right\|_\infty \le \|Q^\star - \hat{Q}^\star\|_\infty + \|\hat{Q}^{\hat{\pi}^\star} - Q^{\hat{\pi}^\star}\|_\infty \le 2\epsilon$$

## Model-Free Analysis: Fitted Q-Iteration, Error Propagation & the Deadly Triad

上面分析的是“先学显式模型 $\hat{P}$ 再规划”的 Model-Based 路径。那像 DQN 这样的 **Model-Free Fitted Q-Iteration (FQI)** 呢？精确 Q-Iteration 是 $Q_{k+1} \leftarrow T Q_k$（其中 $TQ = r + \gamma P \max_a Q$），而 FQI 每步用有限样本平均定义了一个**经验 Bellman 算子** $\hat{T}$：

$$\hat{Q}_{k+1} \leftarrow \arg\min_{\hat{Q} \in \mathcal{F}} \|\hat{Q} - \hat{T}\hat{Q}_k\|, \qquad \hat{T}Q(s,a) = \hat{r}(s,a) + \gamma \sum_{s'} \hat{P}(s' \mid s, a) \max_{a'} Q(s', a')$$

（注：这里的 $\hat{r}, \hat{P}$ 并不是真的去建一个动力学模型，而是我们在批数据上最小化 Bellman 误差时，对同一个 $(s,a)$ 出现过的多条样本隐式取平均所等价的算子！）

误差显然来自两个完全独立的源头：
1. **Sampling Error（采样误差）**：$T \neq \hat{T}$（数据量有限）；
2. **Approximation Error（函数近似误差）**：$\hat{Q}_{k+1} \neq \hat{T}\hat{Q}_k$（函数族 $\mathcal{F}$ 表达能力有限或优化没到底）。

### 1. Bounding Sampling Error ($T \neq \hat{T}$)

对任意固定的 $Q$，把单步经验 Bellman 算子的误差拆成奖励估计误差和转移期望误差：

$$\left|\hat{T}Q(s,a) - TQ(s,a)\right| \le \underbrace{\left|\hat{r}(s,a) - r(s,a)\right|}_{\text{Hoeffding: }\le\, 2R_{\max}\sqrt{\frac{\log(1/\delta)}{2N}}} + \gamma \underbrace{\left|\sum_{s'}\big(\hat{P}(s'\mid s,a) - P(s'\mid s,a)\big)\max_{a'} Q(s', a')\right|}_{\le\, \|\hat{P}(\cdot\mid s,a) - P(\cdot\mid s,a)\|_1 \|Q\|_\infty}$$

再对所有状态-动作对施加 Union Bound，即可得到整个经验算子的采样误差界（`lec-20.pdf` Slide 24 写作）：

$$\|\hat{T}Q - TQ\|_\infty \le 2R_{\max} c_1 \sqrt{\frac{\log(|S||A|/\delta)}{2N}} + c_2 \|Q\|_\infty \sqrt{\frac{\log(|S|/\delta)}{N}}$$

（注：细心的读者会发现这里第二项的根号里是 $\log(|S|/\delta)$ 而非前面离散 $L_1$ 界里的 $|S|\log(1/\delta)$——严谨地说，若用 $\ell_1$ 界加 Union Bound 应带有 $\sqrt{|S|\log(|S||A|/\delta)/N}$；但对**固定**的标量函数 $V(s')=\max_{a'}Q(s',a')$ 直接用 Hoeffding 不等式估计其期望，确实可以消掉 $\sqrt{|S|}$ 因子而只保留 $\log(|S||A|/\delta)$，前提是 $Q$ 与采样数据独立。）

### 2. Bounding Approximation Error & Compounding Over Iterations

接着假设每一步拟合在 $\ell_\infty$ 范数下的单步近似误差不超过 $\epsilon_k$，即 $\|\hat{Q}_{k+1} - T\hat{Q}_k\|_\infty \le \epsilon_k$（这是一个非常强的假设！）。利用 $Q^\star = TQ^\star$ 与 $T$ 的 $\gamma$-压缩性，写出单步误差递推：

$$\begin{aligned}
\|\hat{Q}_k - Q^\star\|_\infty &= \|(\hat{Q}_k - T\hat{Q}_{k-1}) + (T\hat{Q}_{k-1} - TQ^\star)\|_\infty \\
&\le \|\hat{Q}_k - T\hat{Q}_{k-1}\|_\infty + \|T\hat{Q}_{k-1} - TQ^\star\|_\infty \\
&\le \epsilon_{k-1} + \gamma \|\hat{Q}_{k-1} - Q^\star\|_\infty
\end{aligned}$$

把递推式一路展开到第 $0$ 步：

$$\|\hat{Q}_k - Q^\star\|_\infty \le \sum_{i=0}^{k-1} \gamma^i \epsilon_{k-1-i} + \gamma^k \|\hat{Q}_0 - Q^\star\|_\infty$$

令迭代次数 $k \to \infty$，初始误差 $\gamma^k \|\hat{Q}_0 - Q^\star\|_\infty \to 0$，但每一步犯下的单步误差会按折扣级数累积放大 $\frac{1}{1-\gamma}$ 倍：

$$\lim_{k \to \infty} \|\hat{Q}_k - Q^\star\|_\infty \le \sum_{i=0}^{\infty} \gamma^i \max_j \epsilon_j = \frac{1}{1 - \gamma} \|\epsilon\|_\infty$$

### 3. Putting Both Together & Why the Deadly Triad Breaks It

最后把单步总误差 $\|\hat{Q}_k - T\hat{Q}_{k-1}\|_\infty$ 用三角不等式拆成**近似误差 + 采样误差**：

$$\|\hat{Q}_k - T\hat{Q}_{k-1}\|_\infty \le \underbrace{\|\hat{Q}_k - \hat{T}\hat{Q}_{k-1}\|_\infty}_{\text{approximation}} + \underbrace{\|\hat{T}\hat{Q}_{k-1} - T\hat{Q}_{k-1}\|_\infty}_{\text{sampling}}$$

代回上面的渐近界立刻就能看到全局图景：因为采样误差里含有一项 $\|Q\|_\infty = \mathcal{O}\!\left(\frac{R_{\max}}{1-\gamma}\right)$，外面再乘上迭代累积的 $\frac{1}{1-\gamma}$，最终总误差照样按**有效步长的平方 $\frac{1}{(1-\gamma)^2}$** 膨胀！

但整个证明里藏着一个最致命的“作弊”前提（`lec-20.pdf` Slide 22 专门标红提醒）：**我们一直假定投影回归是在 $\ell_\infty$ 范数下做的！** 现实中的深度 RL（DQN、TD3、SAC）全都是在一个由回放池分布 $\mu(s, a)$ 加权的 **$\ell_2$ 范数**（MSE Loss）下做回归：

$$\|\hat{Q}_k - Q^\star\|_{p, \mu} = \left(\mathbb{E}_{(s,a) \sim \mu}\!\left[|\hat{Q}_k(s,a) - Q^\star(s,a)|^p\right]\right)^{1/p}$$

问题就出在几何不相容上：Bellman 算子 $T$ 是 $\ell_\infty$ 压缩，函数投影算子 $\Pi$ 是 $\ell_2$ 压缩，但把两者复合起来得到的 **$\Pi T$ 在任何范数下都不再是压缩映射**！当 **Function Approximation（函数近似）+ Bootstrapping（自举 TD 目标）+ Off-Policy（数据分布 $\mu$ 与目标策略分布错配）** 这三者撞在一起，就构成了强化学习中臭名昭著的 **Deadly Triad（致命三元组）**：某些未被数据分布 $\mu$ 覆盖的角落状态上的微小误差，会被投影放大并经由自举反复反馈回来，最终导致 $Q$ 值彻底发散。在更进阶的理论中，必须引入分布集中系数（concentrability coefficient）才能在加权 $L_p$ 范数下勉强控制这种偏移。

学完探索与理论这两块硬骨头，接下来的两讲 [[21_Midterm_Review_Part1]] 和 [[22_Midterm_Review_Part2]] 将系统串联前半学期所有核心算法与期中高频概念陷阱。
