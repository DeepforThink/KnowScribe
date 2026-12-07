---
title: "Lecture 22: Midterm Review (Part 2: Q-Learning, VI, Control as Inference, MBRL & Offline RL)"
course: "UC Berkeley CS 185/285: Deep Reinforcement Learning (Spring 2026)"
instructor: "Sergey Levine"
sources:
  - "Official Slides (Spring 2026): https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/slides/lec-22.pdf"
  - "Official Video (Spring 2026): https://www.youtube.com/watch?v=HNEJYMVFRMs"
tags:
  - cs285
  - reinforcement-learning
  - midterm-review
  - q-learning
  - variational-inference
  - control-as-inference
  - model-based-rl
  - offline-rl
---

# Lecture 22: Midterm Review (Part 2)

Course Hub: [[00_CS285_Course_Overview]] · Prev: [[21_Midterm_Review_Part1]] · Next: [[23_Advanced_Exploration_and_Skills]]

期中总复习下半场覆盖了后半段最核心的算法家族：**Q-Learning（及非表格发散机制）、Variational Inference（变分推断）、Control as Inference / IRL / RLHF、Model-Based RL、Offline RL**，并收束回前两讲的 Exploration 与 RL Theory。这一讲的信息密度极高，最关键的是看清**同一个根因（尤其是分布偏移、投影破坏压缩性、以及认识不确定性与偶然不确定性的区别）**如何在不同章节反复现身。

## Part 4: Q-Learning & Why Non-Tabular Value Fitting Diverges

从动态规划一路演化到深度 Q-Learning，其实只做了两次“偷懒的 $\max$ 技巧”：
1. **Policy Iteration $\to$ Value Iteration**：不再反复做完整的策略评估+策略改进，直接把贪心改进塞进备份里 $V(\mathbf{s}) \leftarrow \max_{\mathbf{a}} [r(\mathbf{s},\mathbf{a}) + \gamma \mathbb{E}_{\mathbf{s}'}[V(\mathbf{s}')]]$；但这一步仍需要知道转移模型 $P(\mathbf{s}'\mid\mathbf{s},\mathbf{a})$ 才能对所有候选动作做仿真取 $\max$；
2. **Value Iteration $\to$ Q-Learning**：把 $\max$ 挪到下一状态的 $Q$ 值上，直接拟合 $Q(\mathbf{s}, \mathbf{a}) \leftarrow r(\mathbf{s}, \mathbf{a}) + \gamma \mathbb{E}_{\mathbf{s}'}[\max_{\mathbf{a}'} Q(\mathbf{s}', \mathbf{a}')]$。从此彻底摆脱动力学模型，**且完全支持 Off-Policy 数据**！

但真把神经网络塞进去（DQN / DDPG）马上暴露出三大病症与对应处方：
- **样本相关性 & 移动靶子**：用 **Replay Buffer** 打破时间相关性，用冻结/慢更新的 **Target Network** $Q_{\phi'}$ 稳住回归目标 $y_i$；
- **最大化过估计偏差（Maximization Bias）**：由于 $\mathbb{E}[\max(X_1, X_2)] \ge \max(\mathbb{E}[X_1], \mathbb{E}[X_2])$，同一个带噪声的网络既选动作又给动作打分必然系统性高估。离散动作用 **Double Q-Learning** 解耦选择与评估：$y = r + \gamma Q_{\phi'}(\mathbf{s}', \arg\max_{\mathbf{a}'} Q_\phi(\mathbf{s}', \mathbf{a}'))$；连续动作（TD3 / SAC）用 **Clipped Double-Q** 取两个 Critic 里的较小值 $\min(Q_{\phi_1'}, Q_{\phi_2'})$；
- **根本性的不收敛问题（Non-Tabular Divergence）**：表格型 Value Iteration 一定收敛，但**只要引入函数近似，Fitted Value Iteration / DQN 普遍不收敛！**

![[assets/lec22/slide_10.png]]

图中的几何直觉几乎是期中必考题：每一步 Fitted VI 都在做复合算子 $V \leftarrow \Pi \mathcal{B} V$，其中 Bellman 算子 $\mathcal{B}$ 是 **$\ell_\infty$ 范数下的压缩映射**（$\|\mathcal{B}V - \mathcal{B}\bar{V}\|_\infty \le \gamma \|V - \bar{V}\|_\infty$），函数空间投影算子 $\Pi$（最小二乘回归）是 **$\ell_2$ 范数下的非扩张映射**（$\|\Pi V - \Pi \bar{V}\|_2 \le \|V - \bar{V}\|_2$）。但在二维欧氏平面里，沿着 $\ell_\infty$ 靠近目标点 $V^\star$ 一步之后，再往函数流形做正交 $\ell_2$ 投影，完全可能把新的 $V'$ 甩得离 $V^\star$ **更远**！$\Pi \mathcal{B}$ 在任何范数下都不是压缩映射。

## Part 5: Variational Inference, VAEs & Diffusion / State-Space Models

面对带隐变量 $\mathbf{z}$ 的生成模型 $p(\mathbf{x}) = \int p(\mathbf{x} \mid \mathbf{z}) p(\mathbf{z})\, d\mathbf{z}$，直接最大化边际对数似然通常不可积。引入任意变分分布 $q(\mathbf{z})$ 并施加 **Jensen 不等式**，立得 **ELBO（Evidence Lower Bound）**：

$$\log p(\mathbf{x}) \ge \mathbb{E}_{\mathbf{z} \sim q(\mathbf{z})}\!\left[\log p(\mathbf{x}, \mathbf{z}) - \log q(\mathbf{z})\right] = \mathbb{E}_{\mathbf{z} \sim q(\mathbf{z})}\!\left[\log p(\mathbf{x} \mid \mathbf{z})\right] - D_{\mathrm{KL}}\!\left(q(\mathbf{z}) \,\|\, p(\mathbf{z})\right)$$

且准确差值恰好是 $\log p(\mathbf{x}) - \mathrm{ELBO}(q) = D_{\mathrm{KL}}(q(\mathbf{z}) \| p(\mathbf{z} \mid \mathbf{x})) \ge 0$——因此最大化 ELBO 等价于把 $q(\mathbf{z})$ 推向真实后验 $p(\mathbf{z}\mid\mathbf{x})$。把每个样本独立的 $q_i(\mathbf{z})$ 换成共享参数的神经网络编码器 $q_\phi(\mathbf{z} \mid \mathbf{x})$，即得 **Amortized VI / VAE**。

两个极其重要的延伸视角（Spring 2026 重点串联）：
- **Diffusion Models as Hierarchical VAEs**：扩散模型的前向加噪过程就是固定的多层变分编码器 $q(\mathbf{x}_{1:T} \mid \mathbf{x}_0)$，反向去噪过程就是学出来的多层解码器 $p_\theta(\mathbf{x}_{0:T})$，训练目标正是多层 ELBO 的化简形式；
- **Latent State-Space Models（Model-Based RL 桥梁）**：把观测序列 $\mathbf{o}_{1:T}$ 当作 $\mathbf{x}$，把隐状态轨迹 $\mathbf{s}_{1:T}$ 当作隐变量 $\mathbf{z}$，此时先验是**学出来的隐动力学模型** $p(\mathbf{s}_{t+1}\mid\mathbf{s}_t, \mathbf{a}_t)$，解码器是图像重建器 $p(\mathbf{o}_t\mid\mathbf{s}_t)$，编码器是状态推断网络 $q(\mathbf{s}_t\mid\mathbf{o}_{1:t}, \mathbf{a}_{1:t-1})$。

## Part 6: Control as Inference, SAC, Inverse RL & RLHF

把决策写成概率图模型：在每个时间步挂一个二值最优性变量 $\mathcal{O}_t \in \{0, 1\}$，令 $p(\mathcal{O}_t = 1 \mid \mathbf{s}_t, \mathbf{a}_t) = \exp(r(\mathbf{s}_t, \mathbf{a}_t))$（无须预先假设策略最优，只是问“给定全程最优 $\mathcal{O}_{1:T}=1$，动作后验长什么样？”）。

**高频概念陷阱——精确后验推断 vs. 变分控制推断**：
- 如果在随机动力学 $p(\mathbf{s}_{t+1}\mid\mathbf{s}_t, \mathbf{a}_t)$ 下直接做精确反向消息传递 $\beta_t(\mathbf{s}_t, \mathbf{a}_t) = p(\mathcal{O}_{t:T}=1 \mid \mathbf{s}_t, \mathbf{a}_t)$，备份里会出现 $\log \mathbb{E}_{\mathbf{s}_{t+1}}[\exp(V(\mathbf{s}_{t+1}))]$——这是一种**盲目乐观（risk-seeking）**的备份，智能体会幻想“环境会配合我投出好运骰子”！
- 正确的做法是用**变分推断**，把变分分布强制限定为 $q(\tau) = p(\mathbf{s}_1)\prod_t \pi(\mathbf{a}_t\mid\mathbf{s}_t)\, p(\mathbf{s}_{t+1}\mid\mathbf{s}_t, \mathbf{a}_t)$（锁定真实环境动力学不变，只优化策略 $\pi$），最大化 ELBO $\log p(\mathcal{O}_{1:T}=1)$ 瞬间化简为标准 **Maximum Entropy RL** 目标：

$$\max_\pi \sum_{t=1}^{T} \mathbb{E}_{(\mathbf{s}_t, \mathbf{a}_t) \sim q}\!\left[r(\mathbf{s}_t, \mathbf{a}_t) + \mathcal{H}\!\big(\pi(\cdot \mid \mathbf{s}_t)\big)\right]$$

把这套软最优备份（Soft Bellman Backup）与 Off-Policy Actor-Critic + Clipped Double-Q + Reparameterization 结合起来，就是连续控制最能打的标杆算法 **Soft Actor-Critic (SAC)**！

顺着这个概率框架再往前走一步，如果不知道奖励函数、手里只有专家示范，就是 **Inverse RL (IRL)**：通过最大似然学习最优性变量参数 $\psi$（即 $r_\psi$），瓶颈在于配分函数 $Z = \int \exp(r_\psi(\tau))\, d\tau$ 不可积。把它写成对抗形式（**IRL as a GAN**）或直接用普通判别器区分专家与策略样本（**GAIL**，Ho & Ermon）：
- **GAIL 的考题必背优缺点**：优点是优化简单、组件少；致命缺点是**收敛时判别器恒输出 $0.5$、对奖励一无所知，无法把学出来的“奖励”迁移到新环境里重新优化策略**！
- **RLHF（人类偏好强化学习）**：无需专家亲自示范，只需人类对两条轨迹/回复做二选一比较，用 Bradley-Terry 模型（本质就是对回报差做 **Logistic Regression**）训出奖励模型 $r_\psi$，再跑 RL（PPO / GRPO）优化策略。

## Part 7: Model-Based RL & Uncertainty Quantification

Model-Based RL 最大敌人不是模型训不准，而是**策略会专门钻模型误差的空子（Model Exploitation）**——规划器总能精准找到动力学模型盲目幻想高回报的假盲区。治本之道是两条：要么限制策略别离真实数据分布太远（trust region），要么引入**不确定性感知的悲观惩罚（uncertainty-aware pessimism）**。

**核心辨析——Aleatoric vs. Epistemic Uncertainty**：
- **Aleatoric Uncertainty（偶然/统计不确定性）**：环境本身固有的随机性（比如掷骰子或传感器噪声），就算给无穷多数据也消不掉。**只用一个神经网络输出高斯方差（output entropy）只能捕捉 Aleatoric Uncertainty**，在没见过的 OOD 区域它照样可能自信地胡说八道！
- **Epistemic Uncertainty（认识/模型不确定性）**：因为数据没见过、我们对“哪个模型参数才是真的”不确定（“模型对数据很自信，但我们对模型不自信”）。实战里靠 **Bootstrap Ensembles**（独立初始化、不同子采样数据训多个动力学网络）的预测分歧来度量！

工程上，直接靠学习模型从头规划到底（长程 rollout）误差会迅速发散，因此诞生了结合 Model-Free 的混合范式——**MBPO（Model-Based Policy Optimization，Janner et al., 2019）**：**不从初始状态一路推演到终点，而是从真实 Replay Buffer 的中间状态出发，只用模型往前推短短 $k$ 步**，把这些低误差的短程合成片段喂给 SAC 训练，兼得高样本效率与 Model-Free 的渐近性能！

## Part 8: Offline RL & The Offline-to-Online Transition

为什么标准 Off-Policy Q-Learning 搬到完全静态数据集（**Offline RL**）里会彻底训崩？原因并不是“状态分布偏移”，而是 Bellman Backup 里的 $\max_{\mathbf{a}'} Q(\mathbf{s}', \mathbf{a}')$ 会**系统性地选中数据集里从未出现过的 OOD 动作**——对这些反事实动作（counterfactual queries），$Q$ 网络的随机高估永远没机会通过在线试错被纠正，一步步自举会把整张 $Q$ 表推到正无穷！

![[assets/lec22/slide_49.png]]

所有现代 Offline RL 算法，追根溯源都围绕着消除 OOD 动作过估计的**三大原则**展开：

| Paradigm | Core Mechanism | Representative Algorithms & Key Equations |
| :--- | :--- | :--- |
| **Explicit Policy Constraints** | 在 Actor 目标里显式加 KL 惩罚（reverse / forward KL）逼近行为策略 $\pi_\beta$ | **BRAC**, **TD3+BC / AC+BC**：易实现，但往往需要拟合显式 $\pi_\beta$ 且对权重敏感 |
| **Implicit Policy Constraints** | 用对偶闭式解 $\pi^\star(\mathbf{a}\mid\mathbf{s}) \propto \pi_\beta(\mathbf{a}\mid\mathbf{s})\exp(\frac{1}{\lambda}A^\pi(\mathbf{s},\mathbf{a}))$ 规避显式拟合 $\pi_\beta$ | **AWR / AWAC**：直接用经验池样本做**优势加权最大似然（Weighted MLE）** |
| **Pessimism (Value Regularization)** | 主动压低策略/OOD 动作的 $Q$ 值，同时抬高数据内动作的 $Q$ 值 | **CQL**：$\min_Q \alpha(\mathbb{E}_{\mathbf{a}\sim\pi}[Q] - \mathbb{E}_{\mathbf{a}\sim\mathcal{D}}[Q]) + \text{Bellman Err}$ |
| **Avoid OOD Queries Entirely** | 彻底不让任何数据外动作进入 Bellman Backup！ | **IQL**：用 Expectile Regression $L_2^\tau$ 拟合 $V(\mathbf{s})$ 逼近数据内动作的高分位 $Q$，再做 $Q$ 备份与 AWR 提策略 |
| **Model-Based Offline RL** | 在模型预测奖励里直接减去集成不确定性惩罚 $r - \lambda u(\mathbf{s}, \mathbf{a})$ | **MOPO** / **MOReL** |

### Offline-to-Online RL & Diffusion/Flow Actors (IDQL vs. FQL)

如果先用离线数据预训练、再切到在线微调（**Offline-to-Online RL**），会碰到一个非常棘手的现象（`lec-22.pdf` Slide 58）：以 CQL 为例，离线阶段为了防 OOD 把 $Q$ 值压得极度悲观（严重低估），一旦 50k 步切入在线微调，策略成绩反而先断崖式暴跌，白白浪费大量在线步数去重新校准被压扁的 $Q$ 值！

为了把强大的多模态 Diffusion / Flow 行为策略无缝接入离线及在线微调，Spring 2026 重点对比了两种前沿方案：
- **IDQL**（Hansen-Estruch et al.）：用扩散模型拟合行为策略 $\pi_\beta$，测试时采一批候选动作、按 IQL Critic 权重重采样选最优动作。优点是训练完全解耦极稳，缺点是**推理慢（要采很多扩散样本）且无法直接用策略梯度做端到端在线优化**；
- **FQL（Flow Q-Learning，Park, Li & Levine）**：先用 BC 训好流匹配策略 $\pi_{\text{flow}}(\mathbf{a}\mid\mathbf{s}, \mathbf{z})$（输入高斯噪声 $\mathbf{z}$），再训一个**极轻量的单步普通神经网络 Actor** $\pi_\theta(\mathbf{a}\mid\mathbf{s}, \mathbf{z})$，同时最大化 Critic 价值与对同一噪声 $\mathbf{z}$ 下流模型动作的蒸馏正则：

$$J(\theta) = \sum_i \mathbb{E}_{\mathbf{z} \sim p(\mathbf{z})}\!\left[\mathbb{E}_{\mathbf{a} \sim \pi_\theta(\cdot\mid\mathbf{s}_i, \mathbf{z})}[\hat{Q}_\phi^\pi(\mathbf{s}_i, \mathbf{a})] + \mathbb{E}_{\mathbf{a} \sim \pi_{\text{flow}}(\cdot\mid\mathbf{s}_i, \mathbf{z})}[\lambda \log \pi_\theta(\mathbf{a}\mid\mathbf{s}_i, \mathbf{z})]\right]$$

（注：FQL 妙就妙在它**根本不用把梯度反传穿过多步 ODE/扩散采样过程**！普通网络 $\pi_\theta$ 吃进噪声 $\mathbf{z}$ 就能保留多模态表达力、单步极速推理，又能平滑衔接到在线微调。）

## Worked Exam-Style Diagnostic Problems (Parts 4–10)

1. **Q1（IQL vs. CQL 的本质区别）**：为什么 IQL 在离线训练阶段完全不需要像 CQL 那样显式惩罚 OOD 动作？
   - **答**：CQL 在 Bellman Backup 里仍然对当前策略 $\pi$ 采出的动作求期望（这些动作可能是 OOD 的），所以必须靠保守正则把 OOD 的 $Q$ 值压下去；而 IQL 的价值更新完全用数据集里真实出现过的 $(\mathbf{s}, \mathbf{a})$ 做非对称 Expectile 回归来拟合 $V(\mathbf{s})$，再用 $r + \gamma V(\mathbf{s}')$ 回归 $Q(\mathbf{s}, \mathbf{a})$，**整个动态规划过程从头到尾从未查询过任何一条数据集外的动作**！
2. **Q2（AWAC 的隐忧与优势）**：用优势加权最大似然（AWAC / AWR）更新策略，有什么优势和隐患？
   - **答**：优势是无需显式拟合行为策略 $\pi_\beta$、训练极其稳定且天然被限制在数据支撑集内；隐患是如果数据集里的行为策略本身支持集很窄（或者根本没包含最优动作），加权 MLE 只能从已有动作里挑最好的，**永远无法外推到数据支撑集之外**，且权重 $\exp(A/\lambda)$ 对温度 $\lambda$ 和 Critic 噪声敏感。
3. **Q3（为什么探索奖励与理论误差都会按 $1/(1-\gamma)^2$ 膨胀？衔接 [[19_Exploration]] 与 [[20_RL_Theory]]）**：
   - **答**：在 [[20_RL_Theory]] 的 Simulation Lemma 与 Fitted Q-Iteration 分析中可以看到，单步估计误差经过无穷步 Bellman Backup 迭代会放大 $\frac{1}{1-\gamma}$ 倍，而单步转移误差乘上的目标价值函数 $V^\pi$ 或 $Q$ 本身又具有 $\frac{R_{\max}}{1-\gamma}$ 的量级，两相乘积便构成标志性的 $\mathcal{O}\!\left(\frac{1}{(1-\gamma)^2}\right)$ 误差增长规律。

期中复盘告一段落，接下来进入课程后半段的进阶主题——[[23_Advanced_Exploration_and_Skills]] 将展示在**连奖励函数都完全没有**的情况下，智能体如何仅凭信息论与互信息自学出一整套可复用的技能库。
