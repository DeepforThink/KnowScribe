---
title: "Lecture 14: RL with Sequences & LLMs (RLHF, GRPO & DPO)"
course: "UC Berkeley CS 185/285: Deep Reinforcement Learning (Spring 2026)"
instructor: "Sergey Levine"
sources:
  - "Official Slides (Spring 2026): https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/slides/lec-14.pdf"
  - "Official Video (Spring 2026): https://www.youtube.com/watch?v=dlpeF1--e0E"
  - "Official Discussion Section 7 (Spring 2026): https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/sections/section-7.pdf"
  - "Official Homework 4 (Spring 2026): https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/homeworks/hw4.pdf"
tags:
  - cs285
  - llm-rl
  - rlhf
  - grpo
  - dpo
  - pomdp
---

# Lecture 14: RL with Sequences & LLMs (RLHF, GRPO & DPO)

Course Hub: [[00_CS285_Course_Overview]] · Prev: [[13_Control_as_Inference]] · Next: [[15_Model_Based_RL_Part1]]

从 [[05_Policy_Gradients]] 到 [[13_Control_as_Inference]]，我们把策略梯度、PPO、KL 约束和奖励学习全部打磨完毕——而到了 Spring 2026，这些技术最震撼的舞台正是**大语言模型后训练（LLM Post-Training）与推理模型（Reasoning Models）**。本讲紧扣官方 `lec-14.pdf`、`section-7.pdf` 与 `hw4.pdf`，系统拆解 LLM 的 MDP 建模、PPO vs **GRPO**、与 Control as Inference 一脉相承的 **KL 正则化（及 HW4 中的无偏非负采样估计器）**、**Bradley-Terry 偏好奖励模型（RLHF）**、**直接偏好优化（DPO）闭式推导**，并在末尾收束课堂 Bonus 的**部分可观测序列决策（POMDP）**。

## Anatomy of LLM Training: Pre-training, SFT & RL Post-training

现代大语言模型的训练几乎都分为三个清晰阶段：

![[assets/lec14/slide_15.png]]

1. **Pre-training（预训练）**：在海量互联网语料上做下一个词预测（Next-Token Prediction）。Sergey 在课上点破了它的本质：**预训练模型既不是智能体也不是助手，它只是一个“文本补全引擎”**——但为了精准补全任意文本，它被迫吸收了惊人的世界知识。
2. **Supervised Fine-Tuning / Instruction Tuning（SFT）**：在高质量的问答/代码示范集上继续做监督微调（本质上是 [[02_Behavioral_Cloning_Part1]] 的 Behavioral Cloning）。预训练赋予模型**知识**，后训练教会模型**如何调动和表达这些知识**。（注：课上引用了 Zhang et al. 的有趣发现——哪怕在 SFT 里故意把部分答案改错，只要格式对了，模型有时反而能把原本答不出的题答对，说明 SFT 的核心作用常常是激发和格式化已有能力。）但纯靠人类写高质量示范在编程、数学等高门槛任务上成本极高，而且 SFT 无法让模型超越示范者，也难以控制偏好边界。
3. **RL Post-training（强化学习后训练）**：把目标从“模仿数据分布”切换为“直接最大化任务奖励”。按奖励来源主要分成两大阵营：
   - **RL from Human Preferences（RLHF / RLAIF）**：用人类成对偏好数据训练一个奖励模型 $r_\psi$（如 ChatGPT / InstructGPT），擅长对齐开放式对话的有用性与安全性；
   - **RL from Verifiable Rewards（RLVR）**：直接用可自动验证的结果作为奖励——例如“这段代码能否通过单元测试”、“数学题的 `\boxed{NUMBER}` 是否精确匹配标准答案”。模型在纯结果奖励驱动下自发涌现出长链条思考（`<think> ... </think>`）、自我验证与回溯能力（如 DeepSeek-R1）。

## Formulating Autoregressive LLMs as MDPs

要把 RL 算法套到自回归 Transformer 上，有两种完全等价的 MDP 视角（对应 `lec-14.pdf` Slides 20–21）：

### Formulation 1: Contextual Bandit (One-Step Deterministic MDP)

- **状态 $\mathbf{s}$**：整个输入提示词（Prompt / Prefix）$x = (x_0, \dots, x_m)$；
- **动作 $\mathbf{a}$**：模型生成的一整段完整回复（Completion）$y = (y_1, \dots, y_T)$；
- **策略概率**：因为语言模型是自回归的，整条回复的联合概率就是每个 token 条件概率的连乘，对数概率自然变成求和：

$$\pi_\theta(\mathbf{a} \mid \mathbf{s}) = \prod_{t=1}^T \pi_\theta(y_t \mid x, y_{<t}) \quad\Longrightarrow\quad \nabla_\theta \log \pi_\theta(\mathbf{a} \mid \mathbf{s}) = \sum_{t=1}^T \nabla_\theta \log \pi_\theta(y_t \mid x, y_{<t})$$

- **奖励 $r(\mathbf{s}, \mathbf{a})$**：整段回复生成完毕（遇到 `<eos>`）后给出一个标量总奖励，目标即为最大化 $\mathbb{E}_{\mathbf{s} \sim \mathcal{D},\, \mathbf{a} \sim \pi_\theta(\cdot \mid \mathbf{s})}[r(\mathbf{s}, \mathbf{a})]$。

### Formulation 2: Token-Level MDP

把每一个生成的 token 拆成一步决策：
- **状态 $\mathbf{s}_t = (x, y_1, \dots, y_{t-1})$**：当前的完整前缀上下文；
- **动作 $a_t = y_t \in \mathcal{V}$**：从词表 $\mathcal{V}$ 中采样的下一个 token；
- **转移动力学**：完全确定性的字符串拼接 $\mathbf{s}_{t+1} = (\mathbf{s}_t, a_t)$；
- **奖励 $r(\mathbf{s}_t, a_t)$**：若只有终局结果奖励（Outcome Reward），则 $r_1 = \dots = r_{T-1} = 0$，$r_T = r(x, y)$；若引入每步思考的**过程奖励（Process Reward Model, PRM）**或每步的 KL 惩罚，则每个 token 位置都可以有非零中间奖励。

当只用结果奖励且不训 token 级 Critic 时，两种视角在梯度上完全等价；一旦要用 **Per-token Value Function Baseline + GAE** 或**过程奖励**，Token-Level MDP 视角就必不可少。

## Policy Gradients for LLMs: PPO vs. GRPO

写出单步/多步视角下的策略梯度，同样面临 [[05_Policy_Gradients]] 和 [[10_Advanced_Policy_Gradients_TRPO_PPO]] 的老问题：
- **严格 On-Policy（REINFORCE）**：$\nabla_\theta J(\theta) \approx \frac{1}{N}\sum_i \nabla_\theta \log \pi_\theta(\mathbf{a}_i \mid \mathbf{s}_i)\, \hat{A}_i$，每采一批回复只更新一次参数，样本必须立刻扔掉；
- **可控样本复用（PPO）**：保留采样旧策略 $\bar{\pi}$（即 $\pi_{\text{old}}$），对同一批回复做 $K$ 个 epoch 的小批量更新（如 `hw4.pdf` 中 `ppo_epochs = 2`），用 token 级重要性比率 $\rho_{i,t}(\theta) = \frac{\pi_\theta(y_{i,t} \mid x_i, y_{i,<t})}{\pi_{\text{old}}(y_{i,t} \mid x_i, y_{i,<t})}$ 加上裁剪防步子迈太大：

$$\mathcal{L}_{\mathrm{CLIP}}(\theta) = \mathbb{E}\!\left[\min\!\Big(\rho_{i,t}(\theta)\, \hat{A}_{i,t},\; \operatorname{clip}\big(\rho_{i,t}(\theta),\, 1-\epsilon,\, 1+\epsilon\big)\, \hat{A}_{i,t}\Big)\right]$$

真正把 LLM RL 算法一分为二的，是**如何构造低方差的优势估计 $\hat{A}$**。

### Option A: Token-Level Value Function Baseline & GAE (Classic PPO-RLHF)

在经典 InstructGPT / PPO-RLHF 里，我们给 Transformer 额外加一个标量 Value Head（或直接复制一整份同等规模的 Critic 网络）来预测每个生成位置的状态价值 $\hat{V}_\phi^\pi(\mathbf{s}_t)$，再用 GAE 计算每个 token 的优势：

$$\delta_t = \bar{r}(\mathbf{s}_t, a_t) + \gamma \hat{V}_\phi^\pi(\mathbf{s}_{t+1}) - \hat{V}_\phi^\pi(\mathbf{s}_t), \qquad \hat{A}_t^{\mathrm{GAE}} = \sum_{t'=t}^{T} (\gamma\lambda)^{t'-t} \delta_{t'}$$

（注：`lec-14.pdf` Slide 27 特别强调了一个工程坑：**千万不要在 Prompt 部分的 token 上训练 Value Function**，只对生成出来的 Suffix / Completion 部分计算价值损失和策略梯度，因为 Prompt 是环境给的固定输入，不是策略选的动作。）

但为 70B 甚至 671B 的大模型再养一个同等体量的 Critic 网络代价实在太高：
1. **显存与算力直接翻倍**；
2. **在稀疏终局奖励（尤其长达数千 token 的数学推理链）上，逐 token 拟合精准的 $\hat{V}_\phi^\pi$ 极其困难**，Critic 自身的估计偏差很容易把 Actor 带偏。

### Option B: Group Relative Policy Optimization (GRPO, Shao et al., 2024)

既然 [[05_Policy_Gradients]] 已经证明**减去任意只依赖于状态 $\mathbf{s}_i$（即 Prompt $x_i$）的基线 $b(x_i)$ 都严格无偏**，而且在 LLM 里从同一个 Prompt $x_i$ 并行采样 $G$（或 $K$）条独立回复非常便宜——为什么还要大费周章训一个 Critic 呢？直接拿同组 $G$ 条回复的平均奖励当基线就行了！

![[assets/lec14/slide_28.png]]

对每个 Prompt $x_i$，从旧策略 $\pi_{\text{old}}(\cdot \mid x_i)$ 采样一组 $G$ 条回复 $\{y_{i,1}, \dots, y_{i,G}\}$，拿到对应奖励 $\{r_{i,1}, \dots, r_{i,G}\}$，计算**组内相对优势（Group-Relative Advantage）**：

$$A_{i,j} = \frac{r_{i,j} - \mu_i}{\sigma_i + \varepsilon}, \qquad \mu_i = \frac{1}{G}\sum_{k=1}^G r_{i,k}, \qquad \sigma_i = \sqrt{\frac{1}{G}\sum_{k=1}^G (r_{i,k} - \mu_i)^2}$$

这条回复里的所有 token 共享同一个标量优势 $A_{i,j}$：比同组平均答得好的回复获得正优势（拉高概率），比同组平均答得差的获得负优势（压低概率）。**整个 Critic 网络彻底消失，显存砍半、超参大减，而且天然消除了不同难度题目之间的奖励尺度差异！**

结合官方 `hw4.pdf`（Section 2.4–2.6），可以清楚看到 **GR-REINFORCE** 与 **GRPO** 的精确工程实现差异：
- **GR-REINFORCE（严格单轮 on-policy）**：先对每条回复做长度归一化，定义平均对数概率 $\bar{\ell}_i(\theta) = \frac{1}{T_i}\sum_{t=1}^{T_i} \log \pi_\theta(y_{i,t} \mid x_i, y_{i,<t})$（避免长回复仅仅因为 token 多就获得更大梯度权重），优化单次梯度步：

$$\mathcal{L}_{\text{GR-REINFORCE}}(\theta) = -\frac{1}{N}\sum_{i=1}^N A_i\, \bar{\ell}_i(\theta) + \beta\, \widehat{D}_{\mathrm{KL}}(\pi_\theta \,\|\, \pi_{\text{ref}})$$

- **GRPO（可控样本复用，如 `ppo_epochs = 2`）**：在同一批 rollout 上复用多轮，逐 token 计算 PPO 裁剪替代损失并在回复长度与 batch 上取平均：

$$\mathcal{L}_{\mathrm{GRPO}}(\theta) = -\frac{1}{N}\sum_{i=1}^N \frac{1}{T_i}\sum_{t=1}^{T_i} \min\!\Big(\rho_{i,t}(\theta)\, A_i,\; \operatorname{clip}\big(\rho_{i,t}(\theta),\, 1-\epsilon,\, 1+\epsilon\big)\, A_i\Big) + \beta\, \widehat{D}_{\mathrm{KL}}(\pi_\theta \,\|\, \pi_{\text{ref}})$$

（注：HW4 在 Level-5 `math_hard` 上的对照实验非常直观——相同 rollout batch size 下，GR-REINFORCE 每批数据只走 1 步优化，而 GRPO 通过 `ppo_epochs = 2` 做两轮带裁剪的复用更新，前 200 步的样本效率显著领先，且后续社区还衍生出了 Dr.GRPO、DAPO、GSPO 等去除长度偏差和进一步稳定裁剪的变体。）

## KL Regularization, Reward Hacking & The Unbiased Non-Negative KL Estimator

不管是学出来的奖励模型 $r_\psi$ 还是手工设计的规则验证器，都存在**奖励黑客（Reward Hacking）**风险：如果任由策略无约束地最大化 $r(x, y)$，大模型很快会发现奖励模型的盲区——比如输出一串人类完全看不懂但奖励模型打满分的乱码，或者疯狂重复某些讨喜的模板词，彻底忘掉预训练学来的自然语言能力。

解决办法直接呼应了 [[12_Variational_Inference_in_RL]] 的“非均匀动作先验”与 [[13_Control_as_Inference]] 的变分控制目标：**把冻结的参考模型 $\pi_{\text{ref}}$（通常是 RL 启动前的 SFT 模型）当作动作先验，在目标中加入反向 KL 惩罚**：

$$\max_\theta \; \mathbb{E}_{x \sim \mathcal{D},\, y \sim \pi_\theta(\cdot \mid x)}\!\left[r(x, y)\right] - \beta\, \mathbb{E}_{x \sim \mathcal{D}}\!\Big[D_{\mathrm{KL}}\!\big(\pi_\theta(\cdot \mid x) \,\|\, \pi_{\text{ref}}(\cdot \mid x)\big)\Big]$$

等价地，在每个时间步的奖励中减去 KL 惩罚项 $\bar{r}(\mathbf{s}_t, a_t) = r(\mathbf{s}_t, a_t) - \beta\, D_{\mathrm{KL}}(\pi_\theta(\cdot \mid \mathbf{s}_t) \,\|\, \pi_{\text{ref}}(\cdot \mid \mathbf{s}_t))$。回头看上一讲的 MaxEnt RL 目标 $\mathbb{E}[r + \beta \mathcal{H}(\pi)]$：把均匀先验换成参考模型 $\pi_{\text{ref}}$，把熵替换成负 KL 散度，**KL 正则化 LLM RL 在数学上正是带非均匀先验的 Control as Variational Inference！**

### Why HW4 Uses $\hat{k}(a) = e^{\Delta(a)} - \Delta(a) - 1$ Instead of $-\Delta(a)$

实战中还有一个极精妙的数值细节（官方 `hw4.pdf` Section 2.3 专门列了报告必答题）。大语言模型的词表 $|\mathcal{V}|$ 动辄 $10^5$ 级别，如果在每个 token 位置都存完整词表 logits 去算精确全词表 KL $\sum_{a \in \mathcal{V}} \pi_\theta(a \mid s)\log\frac{\pi_\theta(a \mid s)}{\pi_{\text{ref}}(a \mid s)}$，显存和计算开销都会爆炸。因此工程中只取**采样到的那个 token $a \sim \pi_\theta(\cdot \mid s)$** 的对数概率差：

$$\Delta(a) \triangleq \log \pi_{\text{ref}}(a \mid s) - \log \pi_\theta(a \mid s)$$

最朴素的采样估计是 $-\Delta(a) = \log \pi_\theta(a \mid s) - \log \pi_{\text{ref}}(a \mid s)$。它虽然无偏，但有个毛病：**单个样本的 $-\Delta(a)$ 可能是负的！** 只要当前策略在某个采样 token 上概率低于参考模型（$\Delta(a) > 0$），这一项就变成负数，在最小化损失时反而变成了“鼓励偏离”的伪奖励，方差也很大。

现代 LLM RL（如 DeepSeekMath / GRPO / CS285 HW4）普遍采用 Schulman 的 **$k_3$ 估计器**：

$$\hat{k}(a) = e^{\Delta(a)} - \Delta(a) - 1$$

它同时具备两条黄金性质，证明只需要两行：
1. **严格无偏**：当 $a \sim \pi_\theta(\cdot \mid s)$ 时，由于 $\mathbb{E}_{a \sim \pi_\theta}[e^{\Delta(a)}] = \sum_a \pi_\theta(a \mid s)\frac{\pi_{\text{ref}}(a \mid s)}{\pi_\theta(a \mid s)} = \sum_a \pi_{\text{ref}}(a \mid s) = 1$，因此：

$$\mathbb{E}_{a \sim \pi_\theta}\!\left[\hat{k}(a)\right] = \underbrace{\mathbb{E}[e^{\Delta(a)}]}_{=\,1} - \mathbb{E}[\Delta(a)] - 1 = -\mathbb{E}[\Delta(a)] = \mathbb{E}_{a \sim \pi_\theta}\!\left[\log \frac{\pi_\theta(a \mid s)}{\pi_{\text{ref}}(a \mid s)}\right] = D_{\mathrm{KL}}\!\big(\pi_\theta(\cdot \mid s) \,\|\, \pi_{\text{ref}}(\cdot \mid s)\big)$$

2. **逐样本恒非负（方差大幅降低）**：记 $u = e^{\Delta(a)} = \frac{\pi_{\text{ref}}(a \mid s)}{\pi_\theta(a \mid s)} > 0$，则 $\hat{k}(a) = u - \log u - 1$。对任意 $u > 0$，恒有 $u - \log u - 1 \ge 0$，且当且仅当 $u = 1$（即 $\pi_\theta(a \mid s) = \pi_{\text{ref}}(a \mid s)$）时取零！无论策略朝哪个方向偏离参考模型，每个采样 token 贡献的都是非负惩罚。

```python
import torch

def grpo_step_loss(logp_theta, logp_old, logp_ref, advantages, mask, clip_eps=0.2, beta=0.05):
    # logp_*: [B, T], advantages: [B, 1], mask: [B, T] (1 on completion tokens, 0 on prompt/pad)
    ratio = torch.exp(logp_theta - logp_old)
    surr1 = ratio * advantages
    surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * advantages
    pg_per_token = -torch.minimum(surr1, surr2)

    # Unbiased & strictly non-negative sampled-token KL estimator (Schulman k3)
    delta = logp_ref - logp_theta
    kl_per_token = torch.exp(delta) - delta - 1.0

    # Average within each completion first, then across batch (HW4 length normalization)
    seq_lens = mask.sum(dim=-1).clamp_min(1.0)
    pg_loss = ((pg_per_token * mask).sum(dim=-1) / seq_lens).mean()
    kl_loss = ((kl_per_token * mask).sum(dim=-1) / seq_lens).mean()
    return pg_loss + beta * kl_loss
```

## Preference Learning (RLHF), Verifiers & Direct Preference Optimization (DPO)

最后来看奖励函数本身从哪来。

### Bradley-Terry Reward Model & Full RLHF Pipeline

让人类直接给一段回复打“7.3 分还是 7.8 分”非常不靠谱，但让人对比两条回复哪个更好（$\tau_w \succ \tau_l$，Sergey 戏称其为“验光师算法”——“1 号清楚还是 2 号清楚？”）既快又一致。假设人类偏好的概率服从 **Bradley-Terry 模型**（与国际象棋 Elo 评分完全同源）：两条轨迹被选中的概率随其累计奖励呈指数增长：

$$p(\tau_i \succ \tau_j) = \frac{\exp\!\big(r_\psi(\tau_i)\big)}{\exp\!\big(r_\psi(\tau_i)\big) + \exp\!\big(r_\psi(\tau_j)\big)} = \frac{1}{1 + \exp\!\big(-(r_\psi(\tau_i) - r_\psi(\tau_j))\big)} = \sigma\!\big(r_\psi(\tau_i) - r_\psi(\tau_j)\big)$$

其中 $\sigma(z) = \frac{1}{1+e^{-z}}$ 是 Sigmoid 函数。对成对偏好数据集 $\mathcal{D}_{\text{pref}} = \{(x, y_w, y_l)\}$ 做最大似然估计，立刻变成一个极其干净的逻辑回归损失：

$$\psi^\star = \arg\max_\psi \sum_{(x, y_w, y_l) \in \mathcal{D}_{\text{pref}}} \log \sigma\!\Big(r_\psi(x, y_w) - r_\psi(x, y_l)\Big)$$

完整的 PPO-RLHF 系统需要同时在 GPU 显存里协调 **4 个模型**（训练 Actor 与 Critic，冻结 Reference 与 Reward Model，且 Reward Model 通常只在整条生成序列的最后一个 token 位置输出标量分 $r$）：

![[assets/lec14/slide_38.png]]

（注：为什么实战中 RLHF 往往只跑 1 轮或很少几轮“采数据 $\to$ 训 RM $\to$ 跑 RL”？因为人类偏好标注既昂贵又有延迟；而在数学与代码领域，由于 **Verifier Reward（验证器奖励）**可以零人工成本自动在线评判，RLVR 得以跑成千上万步真正的大规模在线探索。对于超长推理链，还可以进一步训练 **Process Reward Model (PRM)** 给思维链的每一步打分，缓解稀疏终局奖励的信用分配难题。）

### Direct Preference Optimization (DPO): Exact Closed-Form Derivation

把上面“KL 正则化 RL 目标”和“Bradley-Terry 偏好模型”拼在一起，还能推导出近年来最优雅的一个理论捷径——**Direct Preference Optimization (DPO, Rafailov et al., 2023)**：**无需单独训练 Reward Model，也无需在线采样跑 RL，直接用静态偏好数据集做一步监督风格优化！**

推导过程完全没有近似，每一步都是严格恒等变换。

**第一步：解出 KL 正则化 RL 目标的闭式最优策略。** 固定任意奖励函数 $r(x, y)$，考察每个提示词 $x$ 上的优化问题：

$$\begin{aligned}
\max_{\pi(\cdot \mid x)}\; \mathbb{E}_{y \sim \pi(\cdot \mid x)}\!\left[r(x, y)\right] - \beta\, D_{\mathrm{KL}}\!\big(\pi(\cdot \mid x) \,\|\, \pi_{\text{ref}}(\cdot \mid x)\big)
&= \max_{\pi(\cdot \mid x)}\; \mathbb{E}_{y \sim \pi(\cdot \mid x)}\!\left[r(x, y) - \beta \log \frac{\pi(y \mid x)}{\pi_{\text{ref}}(y \mid x)}\right] \\
&= \min_{\pi(\cdot \mid x)}\; \beta\, \mathbb{E}_{y \sim \pi(\cdot \mid x)}\!\left[\log \frac{\pi(y \mid x)}{\frac{1}{Z(x)} \pi_{\text{ref}}(y \mid x) \exp\!\left(\frac{1}{\beta} r(x, y)\right)}\right] - \beta \log Z(x) \\
&= \min_{\pi(\cdot \mid x)}\; \beta\, D_{\mathrm{KL}}\!\Big(\pi(\cdot \mid x) \,\Big\|\, \pi^\star(\cdot \mid x)\Big) - \beta \log Z(x)
\end{aligned}$$

其中归一化配分函数为 $Z(x) = \sum_y \pi_{\text{ref}}(y \mid x)\exp\!\left(\frac{1}{\beta} r(x, y)\right)$。因为 $Z(x)$ 不依赖 $\pi$ 且 KL 散度恒非负，当且仅当 $\pi = \pi^\star$ 时取到唯一全局最优：

$$\pi^\star(y \mid x) = \frac{1}{Z(x)}\, \pi_{\text{ref}}(y \mid x) \exp\!\left(\frac{1}{\beta}\, r(x, y)\right)$$

（注：这与 [[13_Control_as_Inference]] 推导出的软最优策略完全同构！）

**第二步：把上式反解，用最优策略 $\pi^\star$ 直接表示隐式奖励 $r(x, y)$。** 两边取对数并移项：

$$r(x, y) = \beta \log \frac{\pi^\star(y \mid x)}{\pi_{\text{ref}}(y \mid x)} + \beta \log Z(x)$$

**第三步：代入 Bradley-Terry 偏好模型，配分函数 $Z(x)$ 神奇消去！** 对同一个提示词 $x$ 下的胜出回复 $y_w$ 和落败回复 $y_l$ 作差，最难算的 $\beta \log Z(x)$ 恰好一正一负彻底抵消：

$$\begin{aligned}
p^\star(y_w \succ y_l \mid x)
&= \sigma\!\Big(r(x, y_w) - r(x, y_l)\Big) \\
&= \sigma\!\left(\beta \log \frac{\pi^\star(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} + \cancel{\beta \log Z(x)} - \beta \log \frac{\pi^\star(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)} - \cancel{\beta \log Z(x)}\right) \\
&= \sigma\!\left(\beta \log \frac{\pi^\star(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi^\star(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}\right)
\end{aligned}$$

用参数策略 $\pi_\theta$ 替换 $\pi^\star$ 做负对数似然最小化，即得 **DPO 损失函数**：

$$\mathcal{L}_{\mathrm{DPO}}(\theta) = -\mathbb{E}_{(x, y_w, y_l) \sim \mathcal{D}_{\text{pref}}}\!\left[\log \sigma\!\left(\beta \log \frac{\pi_\theta(y_w \mid x)}{\pi_{\text{ref}}(y_w \mid x)} - \beta \log \frac{\pi_\theta(y_l \mid x)}{\pi_{\text{ref}}(y_l \mid x)}\right)\right]$$

看清 DPO 的梯度直觉：对隐式奖励差 $\hat{r}_\theta(x, y) = \beta \log \frac{\pi_\theta(y \mid x)}{\pi_{\text{ref}}(y \mid x)}$ 求导，它一边拉高胜出回复的对数似然、一边压低落败回复的对数似然，而且权重系数恰好是模型“当前判错的程度” $\sigma(\hat{r}_\theta(x, y_l) - \hat{r}_\theta(x, y_w))$。（注：DPO 是离线算法，极其轻量好调；但正因为它是离线的，没有在线探索新回复的能力，在数学/代码推理等需要大量试错的场景下，在线 RLVR 如 GRPO 往往仍能达到显著更高的上限。）

## Bonus: RL with Partial Observability (POMDPs & Sequence Models)

`lec-14.pdf` Part 5 顺着“序列决策”这条线，补上了强化学习中一个极其常见却容易被忽视的问题：**部分可观测环境（POMDP）**——当智能体看到的只有局部观测 $\mathbf{o}_t$ 而不是满足马尔可夫性质的底层状态 $\mathbf{s}_t$ 时，会发生什么？

POMDP 有两个非常反直觉的特性：
1. **信息收集动作（Information-Gathering Actions）**：有时最优动作本身不给任何即时奖励，甚至有代价（比如在迷宫里探头看一眼路标），但它能消除隐状态不确定性，带来巨大的未来收益；
2. **最优无记忆策略可能是随机的**：想象一个三格走廊 `A - B(目标) - C`，如果智能体在 A 和 C 看到一模一样的观测（无法分辨自己靠左还是靠右），任何确定性策略（永远往左或永远往右）都会有一半概率永远撞墙卡死，而 $50\%$ 往左、$50\%$ 往右的**随机策略**反而能以概率 $1$ 到达目标 B！

更关键的是，**哪些算法能处理 POMDP，哪些会直接失效？**
- **纯蒙特卡洛 Policy Gradient（REINFORCE）**：如 [[05_Policy_Gradients]] 所证，推导从未用过马尔可夫性，因此把 $\mathbf{s}_t$ 换成 $\mathbf{o}_t$ 依然合法——但它最多只能找到**当前无记忆策略类 $\pi(\mathbf{a}_t \mid \mathbf{o}_t)$ 里的最优解**，无法利用历史记忆；
- **基于价值函数与 Bellman 自举的方法（Q-Learning / Actor-Critic）**：**直接把 $Q(\mathbf{s}_t, \mathbf{a}_t)$ 换成 $Q(\mathbf{o}_t, \mathbf{a}_t)$ 或把 $\hat{V}(\mathbf{s}_t)$ 换成 $\hat{V}(\mathbf{o}_t)$ 是根本行不通的！** 因为 Bellman 方程强依赖马尔可夫性——“每次见到这个状态，不管之前怎么来的，期望未来回报都相同”；但在 POMDP 里，过去的历史观测 $\mathbf{o}_{1:t-1}$ 强烈影响当前观测 $\mathbf{o}_t$ 的真实价值！

要让价值函数与现代 RL 在 POMDP 里重新合法工作，有两条主流出路：
1. **隐状态空间模型（State-Space Models）**：回顾 [[12_Variational_Inference_in_RL]]，用变分推断显式学习一个满足马尔可夫性的隐状态空间 $\mathbf{z}_t \sim q_\phi(\mathbf{z}_t \mid \mathbf{o}_{1:t})$ 与动力学 $p(\mathbf{z}_{t+1} \mid \mathbf{z}_t, \mathbf{a}_t)$，再在隐状态上跑 $Q(\mathbf{z}_t, \mathbf{a}_t)$（缺点是像素重构预测有时很难，而且未必所有像素细节都跟奖励有关）；
2. **历史状态 + 序列模型（History States）**：干脆把**截至当前为止的完整观测历史**定义成状态 $\mathbf{s}_t \triangleq (\mathbf{o}_1, \mathbf{o}_2, \dots, \mathbf{o}_t)$！显然 $\mathbf{s}_{t+1}$ 条件于 $\mathbf{s}_t$ 与过去 $\mathbf{s}_{t-1}$ 绝对独立（因为 $\mathbf{s}_t$ 已经包含了全部过去），**马尔可夫性质自动恢复！** 于是只需用 **RNN / LSTM / Transformer** 吃进观测历史序列来参数化 $Q(\mathbf{o}_{1:t}, \mathbf{a}_t)$ 和 $\pi(\mathbf{a}_t \mid \mathbf{o}_{1:t})$，所有价值函数与 Actor-Critic 算法立刻重新生效——而大语言模型本身，恰好就是这条路线的极致化身。

至此，无模型强化学习、变分控制推断与大语言模型 RL 全部收官；下一讲 [[15_Model_Based_RL_Part1]] 我们将正式切入 **Model-Based RL**，探讨如何显式学习环境动力学模型并用规划（Planning / MPC）把样本效率再往上推一个数量级。
