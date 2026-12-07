---
title: "Lecture 9: Off-Policy Policy Gradients (Importance Sampling, Surrogate Objective & Performance Difference Lemma)"
course: "UC Berkeley CS 185/285: Deep Reinforcement Learning (Spring 2026)"
instructor: "Sergey Levine"
sources:
  - "Official Slides (Spring 2026): https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/slides/lec-9.pdf"
  - "Official Video (Spring 2026): https://www.youtube.com/watch?v=xtZe3ulf6aM"
  - "Official Discussion Section 5 (Spring 2026): https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/sections/section-5.pdf"
tags:
  - cs285
  - reinforcement-learning
  - policy-gradients
  - importance-sampling
  - performance-difference-lemma
  - ppo
---

# Lecture 9: Off-Policy Policy Gradients

Course Hub: [[00_CS285_Course_Overview]] · Prev: [[08_Q_Learning_in_Practice]] · Next: [[10_Advanced_Policy_Gradients_TRPO_PPO]]

前两讲我们领教了 Q-Learning 的超高样本效率，也见识了它在理论与实践上的“脾气”——带函数逼近的 Bellman 迭代 $\Pi\mathcal{B}$ 根本没有收敛保证，非常吃超参和种子。反观 On-Policy Policy Gradients（以及带蒙特卡洛 / GAE 优势估计的 Batch Actor-Critic）：无论 Critic 拟合得多差，用蒙特卡洛回报做优势时梯度都**严格无偏**、训练极稳，这正是它至今统治 **Sim-to-Real 机器人**与 **LLM RL（RLHF / GRPO）** 的根本原因。

但它有一个让人抓狂的硬伤：**每采一大批昂贵的轨迹，只能做唯一一步梯度更新，然后整批数据立刻作废重采！** 如果我们想拿同一批轨迹连续做 $K$ 步（甚至几十步）梯度更新，从第二步起参数 $\theta'$ 就已经偏离了采数据时的旧策略 $\theta$，数据立刻变成了 **Off-Policy**。这一讲我们用 **Importance Sampling** 推导精确的 Off-Policy Policy Gradient、解剖其方差爆炸的根因，并用 **Performance Difference Lemma** 奠定 Surrogate Objective 与 PPO 裁剪机制的数学基石。

## Importance Sampling & Exact Off-Policy Policy Gradient

我们的目标是用**旧行为策略** $\bar{\pi}$（或当前采完数据后冻结的旧策略 $\pi_\theta$，其轨迹分布为 $p_\theta(\tau)$）采出的样本，去评估并优化**新策略** $\pi_{\theta'}$ 的期望回报 $J(\theta')$。

核心工具是统计学里的**重要性采样（Importance Sampling, IS）**恒等式：只要分布 $q(x)$ 覆盖 $p(x)$ 的支撑集（$\mathrm{supp}(p) \subseteq \mathrm{supp}(q)$），就能把对 $p$ 的期望写成对 $q$ 的加权期望：

$$\mathbb{E}_{x \sim p(x)}[f(x)] = \int p(x)\, f(x)\, dx = \int q(x)\,\frac{p(x)}{q(x)}\, f(x)\, dx = \mathbb{E}_{x \sim q(x)}\!\left[\frac{p(x)}{q(x)}\, f(x)\right]$$

套用到 RL 目标 $J(\theta') = \mathbb{E}_{\tau \sim p_{\theta'}(\tau)}[r(\tau)]$ 上，把采样分布换成已知的 $p_\theta(\tau)$：

$$J(\theta') = \mathbb{E}_{\tau \sim p_\theta(\tau)}\!\left[\frac{p_{\theta'}(\tau)}{p_\theta(\tau)}\, r(\tau)\right]$$

这里出现了一个和 REINFORCE 一样美妙的奇迹——展开轨迹概率密度，**所有未知的初始状态分布 $p(\mathbf{s}_1)$ 和环境转移动力学 $p(\mathbf{s}_{t+1} \mid \mathbf{s}_t, \mathbf{a}_t)$ 分子分母全部约掉！**

$$\frac{p_{\theta'}(\tau)}{p_\theta(\tau)} = \frac{\cancel{p(\mathbf{s}_1)} \prod_{t=1}^{H} \pi_{\theta'}(\mathbf{a}_t \mid \mathbf{s}_t)\,\cancel{p(\mathbf{s}_{t+1} \mid \mathbf{s}_t, \mathbf{a}_t)}}{\cancel{p(\mathbf{s}_1)} \prod_{t=1}^{H} \pi_\theta(\mathbf{a}_t \mid \mathbf{s}_t)\,\cancel{p(\mathbf{s}_{t+1} \mid \mathbf{s}_t, \mathbf{a}_t)}} = \prod_{t=1}^{H} \frac{\pi_{\theta'}(\mathbf{a}_t \mid \mathbf{s}_t)}{\pi_\theta(\mathbf{a}_t \mid \mathbf{s}_t)}$$

接下来对新参数 $\theta'$ 求梯度（注意外层期望分布 $p_\theta(\tau)$ 不依赖 $\theta'$，直接把 $\nabla_{\theta'}$ 放进期望里，再套用 Log-Derivative Trick $\nabla_{\theta'} p_{\theta'}(\tau) = p_{\theta'}(\tau)\nabla_{\theta'}\log p_{\theta'}(\tau)$）：

$$\begin{aligned}
\nabla_{\theta'} J(\theta')
&= \nabla_{\theta'} \int p_\theta(\tau)\,\frac{p_{\theta'}(\tau)}{p_\theta(\tau)}\, r(\tau)\, d\tau
= \mathbb{E}_{\tau \sim p_\theta(\tau)}\!\left[\frac{\nabla_{\theta'} p_{\theta'}(\tau)}{p_\theta(\tau)}\, r(\tau)\right] \\
&= \mathbb{E}_{\tau \sim p_\theta(\tau)}\!\left[\frac{p_{\theta'}(\tau)}{p_\theta(\tau)}\,\nabla_{\theta'} \log p_{\theta'}(\tau)\, r(\tau)\right] \\
&= \mathbb{E}_{\tau \sim p_\theta(\tau)}\!\left[\left(\prod_{t=1}^{H} \frac{\pi_{\theta'}(\mathbf{a}_t \mid \mathbf{s}_t)}{\pi_\theta(\mathbf{a}_t \mid \mathbf{s}_t)}\right)\left(\sum_{t=1}^{H} \nabla_{\theta'} \log \pi_{\theta'}(\mathbf{a}_t \mid \mathbf{s}_t)\right)\left(\sum_{t=1}^{H} r(\mathbf{s}_t, \mathbf{a}_t)\right)\right]
\end{aligned}$$

（注：做个快速一致性校验——令 $\theta' = \theta$，连乘比值恒等于 $1$，上式立刻精确退化为 On-Policy 的 REINFORCE 梯度！）

进一步应用**因果律（Causality）**（官方 `section-5.pdf` Eq. 35）：首先丢掉 $t' < t$ 的过去奖励；其次把连乘 IS 权重在时刻 $t$ 拆成前缀 $\prod_{t'=1}^{t}$ 和后缀 $\prod_{t''=t+1}^{H}$；分配进 Reward-to-Go 求和后，对任意未来奖励 $r(\mathbf{s}_{t'}, \mathbf{a}_{t'})$（$t' \ge t$），超过 $t'$ 之后的动作概率比 $\prod_{t''=t'+1}^{H} \frac{\pi_{\theta'}}{\pi_\theta}$ 在给定 $\tau_{1:t'}$ 下的条件期望恒为 $1$，全部可以安全消掉！于是得到**精确的因果 Off-Policy 策略梯度**：

$$\nabla_{\theta'} J(\theta') = \mathbb{E}_{\tau \sim p_\theta(\tau)}\!\left[\sum_{t=1}^{H} \nabla_{\theta'} \log \pi_{\theta'}(\mathbf{a}_t \mid \mathbf{s}_t)\underbrace{\left(\prod_{t'=1}^{t} \frac{\pi_{\theta'}(\mathbf{a}_{t'} \mid \mathbf{s}_{t'})}{\pi_\theta(\mathbf{a}_{t'} \mid \mathbf{s}_{t'})}\right)}_{\text{past-to-present IS product}} \left(\sum_{t'=t}^{H} r(\mathbf{s}_{t'}, \mathbf{a}_{t'})\underbrace{\prod_{t''=t+1}^{t'} \frac{\pi_{\theta'}(\mathbf{a}_{t''} \mid \mathbf{s}_{t''})}{\pi_\theta(\mathbf{a}_{t''} \mid \mathbf{s}_{t''})}}_{\text{future reward IS product}}\right)\right]$$

### Why Exact Off-Policy PG Fails: Exponential Horizon Variance Blowup

虽然上式在数学上**严格无偏**，但在实际长步长（$H = 100 \sim 1000$）任务里却**彻底不可用**：
- 权重是 $t$ 个（乃至 $H$ 个）单步概率比 $\frac{\pi_{\theta'}(\mathbf{a}_{t'} \mid \mathbf{s}_{t'})}{\pi_\theta(\mathbf{a}_{t'} \mid \mathbf{s}_{t'})}$ 的**连乘积**！
- 哪怕单步比值只比 $1$ 略偏一点（比如平均每步是 $0.9$ 或 $1.1$），连乘 $100$ 步后就会呈**关于时间步长 $H$ 的指数级爆炸或坍缩**（$0.9^{100} \approx 2.6 \times 10^{-5}$，$1.1^{100} \approx 1.4 \times 10^4$）；
- 反映在有限样本 batch 上，绝大多数轨迹的权重几乎为 $0$、被彻底忽略，整个梯度估计被极少数权重爆表的“离群轨迹”垄断，有效样本量（Effective Sample Size）塌缩到接近 $1$，**梯度方差呈指数级爆炸**！

## First-Order State-Distribution Approximation & Surrogate Objective

为了干掉那个致命的连乘积，我们换一个视角重写策略梯度——不再对整条轨迹做重要性采样，而是按每一步的**状态-动作边缘分布（state-action marginal）** $p_{\theta'}(\mathbf{s}_t, \mathbf{a}_t) = p_{\theta'}(\mathbf{s}_t)\,\pi_{\theta'}(\mathbf{a}_t \mid \mathbf{s}_t)$ 来写：

$$\begin{aligned}
\nabla_{\theta'} J(\theta')
&= \sum_{t=1}^{H} \mathbb{E}_{(\mathbf{s}_t, \mathbf{a}_t) \sim p_{\theta'}(\mathbf{s}_t, \mathbf{a}_t)}\!\left[\nabla_{\theta'} \log \pi_{\theta'}(\mathbf{a}_t \mid \mathbf{s}_t)\, A^{\pi_{\theta'}}(\mathbf{s}_t, \mathbf{a}_t)\right] \\
&= \sum_{t=1}^{H} \mathbb{E}_{(\mathbf{s}_t, \mathbf{a}_t) \sim p_\theta(\mathbf{s}_t, \mathbf{a}_t)}\!\left[\frac{p_{\theta'}(\mathbf{s}_t)}{p_\theta(\mathbf{s}_t)}\,\frac{\pi_{\theta'}(\mathbf{a}_t \mid \mathbf{s}_t)}{\pi_\theta(\mathbf{a}_t \mid \mathbf{s}_t)}\,\nabla_{\theta'} \log \pi_{\theta'}(\mathbf{a}_t \mid \mathbf{s}_t)\, A^{\pi_{\theta'}}(\mathbf{s}_t, \mathbf{a}_t)\right]
\end{aligned}$$

对照这个精确公式，如果我们在新旧策略离得足够近（$\pi_{\theta'} \approx \pi_\theta$）的前提下，大胆做出**两个近似（“捷径”）**：
1. **忽略未来奖励连乘项**：用旧策略的优势估计 $\hat{A}^{\pi_\theta}(\mathbf{s}_t, \mathbf{a}_t)$ 替代新策略的优势 $A^{\pi_{\theta'}}(\mathbf{s}_t, \mathbf{a}_t)$；
2. **忽略状态分布比值（一阶状态分布近似）**：直接删掉未知且难以估计的 $\frac{p_{\theta'}(\mathbf{s}_t)}{p_\theta(\mathbf{s}_t)}$，只保留当前这一步的**单步动作概率比** $\frac{\pi_{\theta'}(\mathbf{a}_t \mid \mathbf{s}_t)}{\pi_\theta(\mathbf{a}_t \mid \mathbf{s}_t)}$！

这就得到了极其清爽的**代理目标函数（Surrogate Objective）** $L_\theta(\theta')$：

$$L_\theta(\theta') = \sum_{t=1}^{H} \mathbb{E}_{\mathbf{s}_t \sim p_\theta(\mathbf{s}_t)}\!\left[\mathbb{E}_{\mathbf{a}_t \sim \pi_\theta(\cdot \mid \mathbf{s}_t)}\!\left[\frac{\pi_{\theta'}(\mathbf{a}_t \mid \mathbf{s}_t)}{\pi_\theta(\mathbf{a}_t \mid \mathbf{s}_t)}\,\hat{A}^{\pi_\theta}(\mathbf{s}_t, \mathbf{a}_t)\right]\right]$$

对其关于 $\theta'$ 求梯度（利用 $\nabla_{\theta'} \pi_{\theta'} = \pi_{\theta'}\nabla_{\theta'}\log \pi_{\theta'}$），立刻得到我们梦寐以求的、不再有连乘爆炸的多步更新梯度：

$$\nabla_{\theta'} L_\theta(\theta') = \frac{1}{N}\sum_{i=1}^{N}\sum_{t=1}^{H} \frac{\pi_{\theta'}(\mathbf{a}_t^{(i)} \mid \mathbf{s}_t^{(i)})}{\pi_\theta(\mathbf{a}_t^{(i)} \mid \mathbf{s}_t^{(i)})}\,\nabla_{\theta'} \log \pi_{\theta'}(\mathbf{a}_t^{(i)} \mid \mathbf{s}_t^{(i)})\,\hat{A}^{\pi_\theta}(\mathbf{s}_t^{(i)}, \mathbf{a}_t^{(i)})$$

（注：为什么称它为“一阶近似”？因为在 $\theta' = \theta$ 这一个局部点上，状态分布比 $\frac{p_\theta(\mathbf{s}_t)}{p_\theta(\mathbf{s}_t)} = 1$、优势 $A^{\pi_{\theta'}} = A^{\pi_\theta}$，代理目标不仅函数值匹配，其**一阶导数与真实目标梯度完全相等**：$\nabla_{\theta'} L_\theta(\theta')\big|_{\theta'=\theta} = \nabla_\theta J(\theta)$！）

现在我们就可以把原本只能走 1 步的算法改成“多步 Policy Gradient”：先用 $\pi_\theta$ 采一批轨迹、拟合 $\hat{V}_\phi^\pi$ 并算好固定的 $\hat{A}_{\mathrm{GAE}}^{\pi_\theta}$，令 $\theta' \leftarrow \theta$，然后**在同一批数据上对 $L_\theta(\theta')$ 连续跑 $K$ 步梯度上升**，最后更新 $\theta \leftarrow \theta'$。

但等等——刚才我们连砍了两刀（既把 $A^{\pi_{\theta'}}$ 换成了 $A^{\pi_\theta}$，又把 $p_{\theta'}(\mathbf{s}_t)$ 换成了 $p_\theta(\mathbf{s}_t)$），这种“偷工减料”凭什么还能保证策略真的越训越好？答案藏在强化学习理论最核心的引理之一里。

## Exact Proof of the Performance Difference Lemma

换一个思路：与其强行去拟合 Off-Policy 的精确梯度，不如退回 **Policy Iteration** 的目标——我们只要找一个新参数 $\theta'$，使得**策略性能差 $J(\theta') - J(\theta) > 0$**（保证单调改进）就够了！

在折扣无限步长设定下，记 $J(\theta) = \mathbb{E}_{\tau \sim p_\theta(\tau)}\!\left[\sum_{t=0}^{\infty} \gamma^t r(\mathbf{s}_t, \mathbf{a}_t)\right]$。下面零跳步证明 **Performance Difference Lemma**（Kakade & Langford, 2002；官方 `section-5.pdf` Section 4 Eq. 37–47）：

**引理（Performance Difference Lemma）**：对任意两个策略 $\pi_\theta$ 与 $\pi_{\theta'}$，恒有精确恒等式

$$J(\theta') - J(\theta) = \mathbb{E}_{\tau \sim p_{\theta'}(\tau)}\!\left[\sum_{t=0}^{\infty} \gamma^t A^{\pi_\theta}(\mathbf{s}_t, \mathbf{a}_t)\right]$$

**证明**：
第一步，利用 $J(\theta) = \mathbb{E}_{\mathbf{s}_0 \sim p(\mathbf{s}_0)}[V^{\pi_\theta}(\mathbf{s}_0)]$。由于任意策略生成的轨迹 $\tau \sim p_{\theta'}(\tau)$ 的初始状态 $\mathbf{s}_0$ 依然服从同一个初始分布 $p(\mathbf{s}_0)$，可以合法地把期望下标换成 $\tau \sim p_{\theta'}(\tau)$：

$$J(\theta') - J(\theta) = J(\theta') - \mathbb{E}_{\mathbf{s}_0 \sim p(\mathbf{s}_0)}\!\left[V^{\pi_\theta}(\mathbf{s}_0)\right] = J(\theta') - \mathbb{E}_{\tau \sim p_{\theta'}(\tau)}\!\left[V^{\pi_\theta}(\mathbf{s}_0)\right]$$

第二步，对 $V^{\pi_\theta}(\mathbf{s}_0)$ 施展**裂项相消（Telescoping Sum）**技巧——加上又减去从 $t=1$ 到 $\infty$ 的全部折扣价值（因为 $\gamma \in [0, 1)$ 且价值有界，无穷级数绝对收敛）：

$$\begin{aligned}
J(\theta') - J(\theta)
&= J(\theta') - \mathbb{E}_{\tau \sim p_{\theta'}(\tau)}\!\left[\sum_{t=0}^{\infty} \gamma^t V^{\pi_\theta}(\mathbf{s}_t) - \sum_{t=1}^{\infty} \gamma^t V^{\pi_\theta}(\mathbf{s}_t)\right] \\
&= J(\theta') + \mathbb{E}_{\tau \sim p_{\theta'}(\tau)}\!\left[\sum_{t=0}^{\infty} \gamma^t \Big(\gamma V^{\pi_\theta}(\mathbf{s}_{t+1}) - V^{\pi_\theta}(\mathbf{s}_t)\Big)\right]
\end{aligned}$$

第三步，把 $J(\theta') = \mathbb{E}_{\tau \sim p_{\theta'}(\tau)}\!\left[\sum_{t=0}^{\infty} \gamma^t r(\mathbf{s}_t, \mathbf{a}_t)\right]$ 展开并合并到同一个期望与求和号内：

$$\begin{aligned}
J(\theta') - J(\theta)
&= \mathbb{E}_{\tau \sim p_{\theta'}(\tau)}\!\left[\sum_{t=0}^{\infty} \gamma^t r(\mathbf{s}_t, \mathbf{a}_t)\right] + \mathbb{E}_{\tau \sim p_{\theta'}(\tau)}\!\left[\sum_{t=0}^{\infty} \gamma^t \Big(\gamma V^{\pi_\theta}(\mathbf{s}_{t+1}) - V^{\pi_\theta}(\mathbf{s}_t)\Big)\right] \\
&= \mathbb{E}_{\tau \sim p_{\theta'}(\tau)}\!\left[\sum_{t=0}^{\infty} \gamma^t \Big(r(\mathbf{s}_t, \mathbf{a}_t) + \gamma V^{\pi_\theta}(\mathbf{s}_{t+1}) - V^{\pi_\theta}(\mathbf{s}_t)\Big)\right]
\end{aligned}$$

第四步，对每一项在给定 $(\mathbf{s}_t, \mathbf{a}_t)$ 下先对 $\mathbf{s}_{t+1} \sim p(\cdot \mid \mathbf{s}_t, \mathbf{a}_t)$ 取条件期望，恰好就是旧策略的优势函数 $A^{\pi_\theta}(\mathbf{s}_t, \mathbf{a}_t) = r(\mathbf{s}_t, \mathbf{a}_t) + \gamma \mathbb{E}_{\mathbf{s}_{t+1}}[V^{\pi_\theta}(\mathbf{s}_{t+1})] - V^{\pi_\theta}(\mathbf{s}_t)$：

$$J(\theta') - J(\theta) = \mathbb{E}_{\tau \sim p_{\theta'}(\tau)}\!\left[\sum_{t=0}^{\infty} \gamma^t A^{\pi_\theta}(\mathbf{s}_t, \mathbf{a}_t)\right]$$

最后，利用期望的线性性把轨迹期望拆解为每一步的状态-动作边缘期望，再仅对**当前单步动作** $\mathbf{a}_t$ 做重要性采样（没有任何连乘！）：

$$\begin{aligned}
J(\theta') - J(\theta)
&= \sum_{t=0}^{\infty} \mathbb{E}_{\mathbf{s}_t \sim p_{\theta'}(\mathbf{s}_t)}\!\left[\mathbb{E}_{\mathbf{a}_t \sim \pi_{\theta'}(\cdot \mid \mathbf{s}_t)}\!\left[\gamma^t A^{\pi_\theta}(\mathbf{s}_t, \mathbf{a}_t)\right]\right] \\
&= \sum_{t=0}^{\infty} \mathbb{E}_{\mathbf{s}_t \sim p_{\theta'}(\mathbf{s}_t)}\!\left[\mathbb{E}_{\mathbf{a}_t \sim \pi_\theta(\cdot \mid \mathbf{s}_t)}\!\left[\frac{\pi_{\theta'}(\mathbf{a}_t \mid \mathbf{s}_t)}{\pi_\theta(\mathbf{a}_t \mid \mathbf{s}_t)}\,\gamma^t A^{\pi_\theta}(\mathbf{s}_t, \mathbf{a}_t)\right]\right]
\end{aligned}$$

证毕！这个结论令人拍案叫绝：**刚才我们砍的第一刀（用旧策略优势 $A^{\pi_\theta}$ 替代新策略优势 $A^{\pi_{\theta'}}$）根本不是什么近似，而是 100% 精确的恒等式！** 整个式子与我们的代理目标 $L_\theta(\theta')$ 之间，**唯一**剩下的差距只是最外层的状态分布是 $p_{\theta'}(\mathbf{s}_t)$ 还是 $p_\theta(\mathbf{s}_t)$——而下一讲 [[10_Advanced_Policy_Gradients_TRPO_PPO]] 将严格证明，只要把 $\pi_{\theta'}$ 约束在 $\pi_\theta$ 的一个小邻域（Trust Region）内，直接替换成 $p_\theta(\mathbf{s}_t)$ 就能构成 $J(\theta') - J(\theta)$ 的严格下界！

## Making Multi-Step IS Work: Importance Weight Clipping (PPO Preview)

在正式推导 Trust Region 下界之前，先直面一个最直接的实践问题：如果我们现在就拿着刚才的代理目标 $L_\theta(\theta')$，在同一批旧样本上放任优化器连走 $K$ 步梯度上升，会发生什么？

![[assets/lec09/slide_14.png]]

看上图右侧的奖励地形图：旧策略 $\pi_\theta$ 只在蓝色虚线圈里采到了几个零星样本（打叉点，其中偏下方的黄叉回报高、偏上方的蓝叉回报低）。如果无约束地反复优化 $L_\theta(\theta')$，策略会拼命往黄叉方向漂移——此时黄叉处的概率比 $w_t(\theta') = \frac{\pi_{\theta'}(\mathbf{a}_t \mid \mathbf{s}_t)}{\pi_\theta(\mathbf{a}_t \mid \mathbf{s}_t)}$ 越飙越高、蓝叉处的 $w_t(\theta')$ 越压越低。一旦 $w_t(\theta')$ 远远偏离 $1.0$，重要性采样估计量的方差就会失控，策略一头扎进从未采过样本的未知低回报深渊里彻底训崩！

一个极其直接的念头是：**强行给概率比加上上下限截断（Clipping）**，把 $w_t(\theta')$ 限制在 $[1-\epsilon, 1+\epsilon]$ 内（例如 $\epsilon = 0.1$ 或 $0.2$）：

$$w_c(\theta') = \operatorname{clip}\!\left(\frac{\pi_{\theta'}(\mathbf{a}_t \mid \mathbf{s}_t)}{\pi_\theta(\mathbf{a}_t \mid \mathbf{s}_t)},\; 1 - \epsilon,\; 1 + \epsilon\right)$$

但如果你只是天真地直接最大化 $\mathbb{E}[w_c(\theta')\hat{A}_t]$，会立刻掉进一个极隐蔽的陷阱！看看下面两张折线图（左边是正优势 $\hat{A}_t > 0$，右边是负优势 $\hat{A}_t < 0$）：

![[assets/lec09/slide_15.png]]

- 当 $\hat{A}_t > 0$（好动作）时，我们想调高 $w_t$；一旦超过 $1+\epsilon$ 被截断拉平，梯度归零，不再贪婪拉高；
- **但当 $\hat{A}_t < 0$（坏动作）时，假设某一步因为优化其他样本把它的概率比推到了 $w_t > 1+\epsilon$（越往错的方向跑得越远！）**：在天真的单边截断里，右侧斜线在 $1+\epsilon$ 处直接被拉平了！这意味着**策略朝坏方向跑得再远也完全不用付出任何代价（not paying any price for drifting away from data）**！

修正方案优雅至极——取**未截断项与截断项的逐样本最小值（Pessimistic Lower Bound）**，这正是现代 RL 使用最广泛的 **PPO-Clip（Proximal Policy Optimization）** 目标：

$$\mathcal{L}_{\mathrm{CLIP}}(\theta') = \frac{1}{N}\sum_{i=1}^{N}\sum_{t=1}^{H} \min\!\left(\frac{\pi_{\theta'}(\mathbf{a}_t^{(i)} \mid \mathbf{s}_t^{(i)})}{\pi_\theta(\mathbf{a}_t^{(i)} \mid \mathbf{s}_t^{(i)})}\,\hat{A}_t^{(i)},\;\; \operatorname{clip}\!\left(\frac{\pi_{\theta'}(\mathbf{a}_t^{(i)} \mid \mathbf{s}_t^{(i)})}{\pi_\theta(\mathbf{a}_t^{(i)} \mid \mathbf{s}_t^{(i)})},\, 1-\epsilon,\, 1+\epsilon\right)\hat{A}_t^{(i)}\right)$$

再配上两项工程标配——用 GAE 算 $\hat{A}_t^{(i)}$（并用 TD($\lambda$) 拟合 Critic $\hat{V}_\phi^\pi$），以及在目标中额外加上**熵正则项（Entropy Regularization）** $+ c_{\mathrm{ent}}\sum_{i,t} \mathcal{H}(\pi_{\theta'}(\cdot \mid \mathbf{s}_t^{(i)}))$ 防止策略过早塌缩失去探索——一个工业级 PPO 就已经成型了。

但是，从严谨理论的角度，PPO-Clip 究竟是在近似什么？为什么“只要 $\pi_{\theta'}$ 离 $\pi_\theta$ 不太远，忽略状态分布偏移 $p_{\theta'}(\mathbf{s}_t) \neq p_\theta(\mathbf{s}_t)$ 就一定能保证策略性能提升”？下一讲 [[10_Advanced_Policy_Gradients_TRPO_PPO]] 我们给出完整的理论证明，并系统对比 **PPO-KL、Natural Policy Gradient、TRPO 与 PPO-Clip**。
