---
title: "Lecture 24: Multi-Task, Goal-Conditioned, Hierarchical & Meta-RL"
course: "UC Berkeley CS 185/285: Deep Reinforcement Learning (Spring 2026)"
instructor: "Sergey Levine"
sources:
  - "Official Slides (Spring 2026): https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/slides/lec-24.pdf"
  - "Official Video (Spring 2026): https://www.youtube.com/watch?v=zSJ7vDBWkPk"
tags:
  - cs285
  - reinforcement-learning
  - multi-task-rl
  - goal-conditioned-rl
  - her
  - successor-features
  - contrastive-rl
  - hierarchical-rl
  - meta-rl
---

# Lecture 24: Multi-Task, Goal-Conditioned, Hierarchical & Meta-RL

Course Hub: [[00_CS285_Course_Overview]] · Prev: [[23_Advanced_Exploration_and_Skills]] · Next: [[25_Challenges_and_Open_Problems]]

过去几年里，计算机视觉和自然语言处理被通用基础模型（CLIP、SAM、LLMs）彻底改写了游戏规则：与其为分割、分类、问答、摘要分别从零训一堆小模型，不如把所有任务合在一起做多任务预训练，再用少量微调或提示词（prompting）快速适配新任务。这一讲把同样的核心思想引入决策控制，依次打通四个紧密嵌套的范式：**Multi-Task RL、Goal-Conditioned RL（含 HER 与后继特征/对比学习）、Hierarchical RL，以及 Meta-RL**。

## Multi-Task RL: Joint MDPs, Interference & Relabeling

在多任务 RL 中，我们引入一个**任务上下文（task context）** $\omega$（可以是自然语言指令、目标位置、游戏编号或自动驾驶目的地），让策略条件于 $\omega$：$\pi_\theta(\mathbf{a} \mid \mathbf{s}, \omega)$。

从数学形式上看，多任务 RL 和普通单任务 RL **没有任何本质区别**！只要构造一个联合 MDP（joint MDP），在初始状态按 $p(\omega)$ 随机抽取一个子任务 $\mathcal{M}_\omega$ 并把 $\omega$ 拼到状态里 $\tilde{\mathbf{s}} = (\mathbf{s}, \omega)$，照搬任意单任务 RL 算法即可训练（HW4 已经亲手写过）。这样多任务联合训练不仅能共享底层物理表征、加速所有任务的学习，还能为新任务提供强先验迁移——这些可迁移知识可以分别寄存在 **$Q$-函数**（哪些状态/动作有价值）、**策略**（哪些动作永远没用）、**动力学模型**（世界物理定律）或**隐层表征**里。

但实战中，多任务 RL 比多任务监督学习难训得多，核心阻力是 **梯度/探索干扰（Ray Interference，Schaul et al.）**：简单任务很快学会并开始疯狂刷高回报，在共享网络容量和采样预算下直接把困难任务挤出学习轨道，导致整体陷入平台期！缓解这一顽疾的两把利器是：
1. **Curriculum（课程学习）**：按难度渐进排布任务，让简单任务铺路而不是抢占资源；
2. **Relabeling（事后重标注）**：把经验池里为任务 $\omega$ 采集的历史轨迹，拿去替换成另一个上下文 $\omega'$ 重新算奖励——一种极其强力的 RL 数据增广技巧，把每条样本的利用效率榨干。

## Goal-Conditioned RL, HER & Value Geometry

**Goal-Conditioned RL（目标条件强化学习）**是多任务 RL 中最优雅的特例：任务上下文直接就是一个目标状态 $\mathbf{g} \in \mathcal{S}$，策略写作 $\pi_\theta(\mathbf{a} \mid \mathbf{s}, \mathbf{g})$。它的巨大魅力在于**无需为每个任务手工设计复杂奖励**（只需判断到没到 $\mathbf{g}$），而且学成后能对任意新目标实现 **zero-shot 泛化**。

### Hindsight Experience Replay (HER)

目标条件 RL 的最大痛点是奖励极度稀疏：让机械臂把冰球推到指定坐标 $\mathbf{g}_{\text{commanded}}$，初期随机乱推 99.9% 的轨迹全拿 $0$ 分，完全学不到任何梯度。**Hindsight Experience Replay（HER，Andrychowicz et al., 2017）**的一句话洞见彻底扭转了局面：**一条对于“指定目标”失败了的轨迹，对于它实际到达的那些状态而言，恰恰是一条完美成功的轨迹！**

![[assets/lec24/slide_18.png]]

在具体实现中（如图中的 Off-Policy Actor-Critic）：把交互得到的 $(\mathbf{s}_i, \mathbf{a}_i, \mathbf{s}_i', \mathbf{g}_i)$ 存入 Replay Buffer；每次采样 batch 训练时，按一定比例（比如 50%）保留原指令目标 $\mathbf{g}_{\text{commanded}}$，另外 50% 把目标**事后重标注**为同一条轨迹后续实际到达的状态 $\mathbf{g}_{\text{reached}}$ 并重算奖励 $r(\mathbf{s}_i, \mathbf{a}_i, \mathbf{g}_{\text{reached}})$。瞬间把寸草不生的稀疏奖励变成了稠密的正反馈信号！

（注：回答 Slide 18 黄色框的经典考题——**为什么 HER 必须配合 Off-Policy 算法使用？** 因为经验池里的动作 $\mathbf{a}_i$ 当初是在指令 $\mathbf{g}_{\text{commanded}}$ 下由 $\pi(\cdot \mid \mathbf{s}_i, \mathbf{g}_{\text{commanded}})$ 采出来的；一旦你把目标偷偷改写成 $\mathbf{g}_{\text{reached}}$，动作分布就不再匹配新条件策略 $\pi(\cdot \mid \mathbf{s}_i, \mathbf{g}_{\text{reached}})$ 了！用 On-Policy 策略梯度直接算会严重有偏，必须靠 Off-Policy $Q$-learning / Actor-Critic 消化。）

### Geometry of Goal-Conditioned Value Functions

如果把目标到达奖励设为每步扣 $1$ 分、到达即终止：$r(\mathbf{s}, \mathbf{a}, \mathbf{g}) = -\delta(\mathbf{s} \neq \mathbf{g})$ 且 $\gamma = 1$，那么最优价值函数满足：

$$V(\mathbf{s}, \mathbf{g}) = \begin{cases} -1 + \mathbb{E}_{\mathbf{s}'}[V(\mathbf{s}', \mathbf{g})], & \mathbf{s} \neq \mathbf{g} \\ 0, & \mathbf{s} = \mathbf{g} \end{cases}$$

此时 $-V(\mathbf{s}, \mathbf{g})$ 恰好等于从 $\mathbf{s}$ 到 $\mathbf{g}$ 的期望最短步数，天然具备**拟度量（quasimetric）的几何结构**，对任意中间路标点 $\mathbf{w}$ 满足三角不等式（用正距离 $d(\mathbf{s}, \mathbf{g}) = -V(\mathbf{s}, \mathbf{g})$ 写即为 $d(\mathbf{s}, \mathbf{g}) \le d(\mathbf{s}, \mathbf{w}) + d(\mathbf{w}, \mathbf{g})$；`lec-24.pdf` Slide 19 直接以距离直觉简记为 $V(\mathbf{s}, \mathbf{g}) \le V(\mathbf{s}, \mathbf{w}) + V(\mathbf{w}, \mathbf{g})$，读符号时注意负号方向）。这种几何性质既可以当作训练目标条件价值函数的辅助正则项（Kaelbling），也可以直接拿来在隐空间做长程路标规划（Nasiriany et al., *Planning with Goal-Conditioned Policies*）。

## Successor Representations, Successor Features & Contrastive RL

换个角度看：一个知道“从 $\mathbf{s}$ 出发有多容易到达任意未来状态 $\mathbf{g}$”的目标条件价值函数，其实很像一个**隐式动力学模型**！沿着这条线索追问“为了评估一个策略，我们到底需要什么样的模型？”，就自然引出了强化学习中极为优美的 **Successor Representation（后继表征，Dayan, 1993）**。

把策略 $\pi$ 的折扣价值函数按未来访问到的状态重新归类求和：

$$V^\pi(\mathbf{s}_t) = \sum_{t'=t}^{\infty} \gamma^{t'-t} \mathbb{E}_{p(\mathbf{s}_{t'} \mid \mathbf{s}_t)}[r(\mathbf{s}_{t'})] = \frac{1}{1-\gamma} \sum_{\mathbf{s}} \underbrace{\left[(1-\gamma)\sum_{t'=t}^{\infty} \gamma^{t'-t} p(\mathbf{s}_{t'} = \mathbf{s} \mid \mathbf{s}_t)\right]}_{p_\pi(\mathbf{s}_{\text{future}} = \mathbf{s} \mid \mathbf{s}_t) \;\triangleq\; \mu_{\mathbf{s}}^\pi(\mathbf{s}_t)} r(\mathbf{s}) = \frac{1}{1-\gamma}\,\mu^\pi(\mathbf{s}_t)^\top \vec{r}$$

这里的向量 $\mu^\pi(\mathbf{s}_t)$ 就是 **Successor Representation (SR)**（乘上 $1-\gamma$ 只是为了归一化成合法的概率分布）：它把**环境动力学+策略行为**（$\mu^\pi$）和**任务奖励**（$\vec{r}$）彻底解耦成一次简单的内积！只要奖励函数换了，根本不用重新跑 RL，算一次点积就能瞬间得到新任务的策略价值。

### 1. Successor Features & Generalized Policy Improvement (Barreto et al., 2016)

在超大状态空间里直接预测每个状态 $\mathbf{s}$ 的占用率维数太高。但如果奖励可以写成低维状态特征的线性组合 $r(\mathbf{s}) = \phi(\mathbf{s})^\top \mathbf{w}$，只需学习**后继特征（Successor Features）** $\psi^\pi(\mathbf{s}_t, \mathbf{a}_t) = \mathbb{E}_\pi\!\left[\sum_{t'=t}^\infty \gamma^{t'-t}\phi(\mathbf{s}_{t'}) \mid \mathbf{s}_t, \mathbf{a}_t\right]$，它同样满足标准 Bellman 方程，可直接用 TD 备份学习：

$$\psi^\pi(\mathbf{s}_t, \mathbf{a}_t) = \phi(\mathbf{s}_t) + \gamma\,\mathbb{E}_{\mathbf{s}_{t+1}, \mathbf{a}_{t+1}}\!\left[\psi^\pi(\mathbf{s}_{t+1}, \mathbf{a}_{t+1})\right], \qquad Q^\pi(\mathbf{s}_t, \mathbf{a}_t) = \psi^\pi(\mathbf{s}_t, \mathbf{a}_t)^\top \mathbf{w}$$

拿到新任务后，只需收集少量奖励样本做线性回归拟合 $\mathbf{w}$，立刻免费恢复 $Q^\pi$：
- **单策略恢复**：取 $\pi'(\mathbf{s}) = \arg\max_{\mathbf{a}} \psi^\pi(\mathbf{s}, \mathbf{a})^\top \mathbf{w}$，等价于从旧策略 $\pi$ 出发做**一步 Policy Iteration**（一定比原策略好，但通常还不是最优）；
- **多策略通用策略改进（GPI）**：事先为一组多样化基策略 $\{\pi_1, \dots, \pi_K\}$ 分别学好后继特征 $\{\psi^{\pi_k}\}$，新任务到来时在每个状态逐点挑选最强的那个基策略：

$$\pi'(\mathbf{s}) = \arg\max_{\mathbf{a}} \max_{k} \psi^{\pi_k}(\mathbf{s}, \mathbf{a})^\top \mathbf{w}$$

### 2. Continuous Successor Representations, C-Learning & Contrastive RL

在连续状态空间里，SR 的 Bellman 方程里含有一项指示函数 $(1-\gamma)\delta(\mathbf{s}_t = i)$——对任何采出的连续状态几乎处处为 $0$，根本没法直接做 TD 回归！

**C-Learning & Contrastive RL（Eysenbach, Salakhutdinov & Levine, 2020）** 给出了一个堪称艺术品级别的解法：**把连续后继密度估计转化成一个二分类对比学习问题！**
构造正负样本对：
- 正样本 $\mathcal{D}_+$：从当前轨迹 $(\mathbf{s}_t, \mathbf{a}_t)$ 往后按几何分布 $\Delta \sim \mathrm{Geom}(\gamma)$ 抽一个真正到达的未来状态 $\mathbf{s}_{\text{future}} = \mathbf{s}_{t+\Delta} \sim p^\pi(\mathbf{s}_{\text{future}} \mid \mathbf{s}_t, \mathbf{a}_t)$，标为 $F = 1$；
- 负样本 $\mathcal{D}_-$：从整个回放池随机抽一个无关状态 $\mathbf{s}_{\text{future}} \sim p^\pi(\mathbf{s})$，标为 $F = 0$。

用标准交叉熵（cross-entropy loss）训练二分类器 $C(\mathbf{s}_t, \mathbf{a}_t, \mathbf{s}_{\text{future}}) = p^\pi(F=1 \mid \mathbf{s}_t, \mathbf{a}_t, \mathbf{s}_{\text{future}})$。由贝叶斯公式，最优分类器满足：

$$p^\pi(F=1 \mid \mathbf{s}_t, \mathbf{a}_t, \mathbf{s}_{\text{future}}) = \frac{p^\pi(\mathbf{s}_{\text{future}} \mid \mathbf{s}_t, \mathbf{a}_t)}{p^\pi(\mathbf{s}_{\text{future}} \mid \mathbf{s}_t, \mathbf{a}_t) + p^\pi(\mathbf{s}_{\text{future}})} \quad\Longrightarrow\quad \frac{p^\pi(F=1 \mid \mathbf{s}_t, \mathbf{a}_t, \mathbf{s}_{\text{future}})}{p^\pi(F=0 \mid \mathbf{s}_t, \mathbf{a}_t, \mathbf{s}_{\text{future}})} = \frac{p^\pi(\mathbf{s}_{\text{future}} \mid \mathbf{s}_t, \mathbf{a}_t)}{p^\pi(\mathbf{s}_{\text{future}})}$$

注意分母 $p^\pi(\mathbf{s}_{\text{future}})$ 与当前动作 $\mathbf{a}_t$ 完全无关！因此**分类器的对数几率（logit）直接与精确的目标条件 $Q$-函数成正比**——无需手工设计奖励、无需做不稳定的 TD 回归，纯靠对比交叉熵就能训出强大的 On-Policy 目标条件 Critic（进一步把正样本换成递归自举目标，就得到 Off-Policy 的 **C-Learning**）。

## Hierarchical RL: From Options to Goal & Language Hierarchies

当任务跨度长达数千步（比如“先推开红箱子、再爬上台阶拿钥匙”），在单步电机力矩层面做探索和信用分配极其困难。**Hierarchical RL（分层强化学习）** 把决策拆成不同时间尺度：

- **经典 Options 框架**：定义一个 Option（宏动作）为三元组 $\mathbf{o} = (I_{\mathbf{o}}, \pi_{\mathbf{o}}, \beta_{\mathbf{o}})$——启动状态集合 $I_{\mathbf{o}}$、内部子策略 $\pi_{\mathbf{o}}$、终止概率 $\beta_{\mathbf{o}}$。高层策略在扩展动作空间 $\mathcal{O} \cup \mathcal{A}$ 上运行半马尔可夫决策过程（SMDP）备份（设选项持续了 $h$ 步）：

$$Q(\mathbf{s}_t, \mathbf{o}_t) \leftarrow \sum_{t'=t}^{t+h-1} r(\mathbf{s}_{t'}) + \gamma^h \max_{\mathbf{o}_{t+h}:\, \mathbf{s}_{t+h} \in I_{\mathbf{o}_{t+h}}} Q(\mathbf{s}_{t+h}, \mathbf{o}_{t+h})$$

虽然理论上很美，但实战中**好的 Options 从哪来**一直是个死结；如果连着高层策略端到端联合硬训（如 Option-Critic，Bacon et al.），选项往往会退化成单步动作或全包单个大策略，把分层优势抵消殆尽。

- **现代极简视角：Options 本质上就是一个多任务策略！** 直接划掉繁琐的 $I_{\mathbf{o}}$ 和 $\beta_{\mathbf{o}}$，规定高层策略 $\pi_{\text{hi}}$ 每隔固定 $k$ 步切换一次底层指令，立刻派生出三大极实用的现代分层架构：
  1. **Skill Hierarchy（技能分层）**：先用第 23 讲的无监督技能发现（DIAYN）训好底层 $\pi_{\text{lo}}(\mathbf{a}\mid\mathbf{s}, \mathbf{z})$，再用普通 RL 以 $k$ 步为周期训高层 $\pi_{\text{hi}}(\mathbf{z}\mid\mathbf{s})$；
  2. **Goal-Conditioned Hierarchy（HIRO，Nachum et al.）**：让高层每隔 $k$ 步直接输出一个**子目标状态 $\mathbf{g}$**，交给目标条件底层策略 $\pi_{\text{lo}}(\mathbf{a}\mid\mathbf{s}, \mathbf{g})$ 去执行！（注：当高层和底层同时 Off-Policy 联合训练时，有一个极其隐蔽的坑——回放池里旧的高层转换 $(\mathbf{s}_t, \mathbf{g}_t, \mathbf{s}_{t+k})$ 对应的底层 $\pi_{\text{lo}}$ 已经更新换代了，导致高层眼中的“环境转移”是非平稳的！HIRO 的核心技巧正是**高层 Off-Policy Relabeling**：从历史段里重新挑选一个最能让**当前** $\pi_{\text{lo}}$ 复现那 $k$ 步底层动作的替代子目标 $\tilde{\mathbf{g}}_t$，重新标注后再喂给高层 Critic！）
  3. **Language Hierarchy（ArCHer，Zhou et al.）**：让高层指令 $\mathbf{z}$ 直接是一句自然语言文本 $\ell$！在多轮对话或网页操作任务中，高层在**话语级（utterance-level）**做 Off-Policy 价值估计与规划，底层在 **token 级**用 LLM RL 跟随生成具体文本，大幅压缩长程信用分配的跨度。

## Meta-RL: Learning to Explore & In-Context Adaptation as a POMDP

最后把多任务 RL 再往前推一步：在多任务 RL 中，测试时任务上下文 $\phi_i$ 是**直接告诉智能体的**；但在 **Meta-RL（元强化学习）**中，面对一个新任务 $\mathcal{M}_i$（比如让机器狗以某个未知速度奔跑，或把冰球打到某个隐藏目标点），上下文 $\phi_i$ 是**未知的**——智能体必须自己去环境里交互试探，从历史经验 $\mathcal{D}_i = \{(s_1, a_1, s_2, r_1), \dots, (s_T, a_T, s_{T+1}, r_T)\}$ 中在线推断出 $\phi_i = f_\theta(\mathcal{M}_i)$！

也就是说，Meta-RL 的元学习器 $f_\theta$ 必须同时学会两件事：**不仅要学会怎么用收集到的经验快速改进策略，更要学会怎么主动选择探索动作去探测当前任务！**

### Recurrent Meta-RL (`RL²`) & Meta-Episodes

最简洁优雅的实现就是**带记忆的循环策略（Recurrent / Transformer Meta-RL）**：把每一步的四元组 $(s_t, a_t, s_{t+1}, r_t)$ 依次喂进 RNN（或上下文 Transformer），把隐状态 $h_i$ 连同元参数 $\theta_\pi$ 一同视为当前任务适配后的策略参数 $\phi_i = [h_i, \theta_\pi]$。

这里有一个**决定成败的关键细节**：把在同一个未知任务 $\mathcal{M}_i$ 上连续跑的若干个回合拼接成一个 **Meta-Episode**，**在普通 episode 结束重置环境位置时，绝对不能清空 RNN 的隐状态 $h_i$！**

![[assets/lec24/slide_51.png]]

图中的小鼠找奶酪迷宫把原理演活了：第一回合小鼠不知道奶酪藏在右上还是右下，它先往右探了一下发现没奖励（绿箭头），**把这条“右下没奶酪”的负信息保留在隐状态 $h$ 里**；第二回合位置重置后，它直奔右上拿到奶酪（蓝箭头）；后面所有回合一路狂吃（黄箭头）。只需要在整段 Meta-Episode 上用标准 RL 最大化总回报 $\theta^\star = \arg\max_\theta \mathbb{E}_{\pi_\theta}[\sum_{t=0}^T r(s_t, a_t)]$，**循环策略就会自动涌现出近乎贝叶斯最优的主动探索策略！**

### Grand Unification: Meta-RL $\equiv$ Solving a POMDP

把镜头拉远，你会发现 Meta-RL 在数学上根本不是什么新物种——它就是第 4 讲讲过的 **POMDP**！
只需把不可观测的任务标识 $z$ 拼进真实状态，定义增广状态空间 $\tilde{\mathcal{S}} = \mathcal{S} \times \mathcal{Z}$、增广状态 $\tilde{\mathbf{s}} = (\mathbf{s}, z)$，而观测空间退化为 $\tilde{\mathcal{O}} = \mathcal{S}$、观测 $\tilde{\mathbf{o}} = \mathbf{s}$：
- 所谓“快速学习一个新任务”，本质上就是**从观测-动作-奖励历史序列中在线做隐状态估计（推断后验 $p(z \mid \text{context})$）**；
- 求解这个增广 POMDP $\tilde{\mathcal{M}}$ 就完全等价于 Meta-RL！带记忆的循环/Transformer 策略就是最直接的 **In-Context Learning** 解法；其他经典流派（如用变分编码器显式推断后验 $q(z\mid\text{context})$ 的 PEARL，或用内环梯度下降快速微调参数的 MAML）都只是在用不同归纳偏置求解同一个隐任务 POMDP。

走到这里，CS 185/285 的全部核心算法版图已经全部拼齐。终章 [[25_Challenges_and_Open_Problems]] 我们将跳出具体公式，跟随 Sergey 一起审视 2026 年深度强化学习真正能做什么、离真实世界的通用智能还差什么，以及下一代 RL 研究真正值得押注的开放前沿。
