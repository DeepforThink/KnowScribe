---
title: "Lecture 23: Advanced Exploration and Skill Learning"
course: "UC Berkeley CS 185/285: Deep Reinforcement Learning (Spring 2026)"
instructor: "Sergey Levine"
sources:
  - "Official Slides (Spring 2026): https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/slides/lec-23.pdf"
  - "Official Video (Spring 2026): https://www.youtube.com/watch?v=O5jPvCAPytI"
tags:
  - cs285
  - reinforcement-learning
  - exploration
  - unsupervised-rl
  - skill-discovery
  - diayn
  - skew-fit
  - go-explore
---

# Lecture 23: Advanced Exploration and Skill Learning

Course Hub: [[00_CS285_Course_Overview]] · Prev: [[22_Midterm_Review_Part2]] · Next: [[24_Multi_Task_and_Hierarchical_RL]]

第 19 讲讲的乐观探索（伪计数、RND）假设环境里**至少还存在一个外部奖励函数**，探索加成只是帮忙把智能体推到能撞见奖励的地方。这一讲把问题再往前推到极致：**如果训练阶段根本没有任何奖励函数（completely unsupervised RL），智能体该怎么在环境里自己“玩耍”，为未来未知的下游任务做好准备？**

把一只什么奖励都没有的机器人丢进厨房，如果它能通过无监督探索学会一套多样化的子技能（拿起杯子、拉开抽屉、按动开关），不仅能瞬间铺开整个行为空间覆盖率，还能在下游任务揭晓时直接复用这些技能，或无缝接入下一讲的分层强化学习（Hierarchical RL）。

## Information Theory in RL: Coverage vs. Control Authority

要想在没有外部奖励时给“有趣的探索行为”写一个干净的数学目标，信息论提供了两个最核心的标尺：

- **熵（Entropy）**衡量分布 $p(\mathbf{x})$ 铺得有多“宽”：

$$\mathcal{H}\big(p(\mathbf{x})\big) = -\mathbb{E}_{\mathbf{x} \sim p(\mathbf{x})}\!\left[\log p(\mathbf{x})\right]$$

- **互信息（Mutual Information）**衡量两个随机变量 $\mathbf{x}, \mathbf{y}$ 之间的统计依赖程度（越依赖互信息越高，相互独立则为 $0$）：

$$\mathcal{I}(\mathbf{x}; \mathbf{y}) = D_{\mathrm{KL}}\!\big(p(\mathbf{x}, \mathbf{y}) \,\|\, p(\mathbf{x})p(\mathbf{y})\big) = \mathbb{E}_{(\mathbf{x}, \mathbf{y}) \sim p(\mathbf{x}, \mathbf{y})}\!\left[\log \frac{p(\mathbf{x}, \mathbf{y})}{p(\mathbf{x})p(\mathbf{y})}\right] = \mathcal{H}\big(p(\mathbf{y})\big) - \mathcal{H}\big(p(\mathbf{y} \mid \mathbf{x})\big)$$

把这两个量直接映射到强化学习的策略状态分布上，立刻蹦出两种截然不同的无监督探索原则：

1. **State Marginal Entropy（状态边际熵最大化 / State Marginal Matching）**：记 $\pi(\mathbf{s})$ 为策略 $\pi$ 诱导出的状态边际分布，最大化 $\mathcal{H}(\pi(\mathbf{s}))$ 就是在数学上迫使策略尽可能**均匀覆盖**整个可达状态空间（最大化 coverage）。
2. **Empowerment（赋权，Polani et al.）**：最大化当前动作（或动作序列）与未来状态之间的互信息：

$$\mathcal{I}(\mathbf{a}_t; \mathbf{s}_{t+1}) = \mathcal{H}(\mathbf{s}_{t+1}) - \mathcal{H}(\mathbf{s}_{t+1} \mid \mathbf{a}_t)$$

这个公式的物理直觉极其深刻——它在信息论意义上量化了智能体的**控制权（control authority）**：第一项 $\mathcal{H}(\mathbf{s}_{t+1})$ 要求你能到达尽可能多样的未来状态；第二项 $-\mathcal{H}(\mathbf{s}_{t+1} \mid \mathbf{a}_t)$ 要求你选定动作后，未来状态必须是**高度可预测、受你掌控的**！

（注：把 Empowerment 和第 19 讲的 **Noisy TV Problem** 对照看简直拍案叫绝——面对随机闪雪花的电视机，虽然 $\mathcal{H}(\mathbf{s}_{t+1})$ 极大，但条件熵 $\mathcal{H}(\mathbf{s}_{t+1} \mid \mathbf{a}_t)$ 同样极大，两项一减互信息 $\mathcal{I}(\mathbf{a}_t; \mathbf{s}_{t+1}) = 0$！互信息目标天生免疫不可控的偶然随机噪声。）

## Unsupervised Skill Discovery: DIAYN & Variational Mutual Information

直接去优化一步动作的 Empowerment 格局还是小了，我们真正想要的是**时间上延续的多样化技能（skills）**。令策略条件于一个离散（或连续）技能索引 $z \sim p(z)$：$\pi(\mathbf{a} \mid \mathbf{s}, z)$。直观上，一个好的技能库应该满足：**不同的技能 $z$ 去往状态空间中互不重叠的区域——换句话说，只要看智能体当前处在哪个状态 $\mathbf{s}$，就能一眼猜出它正在执行几号技能 $z$！**

由此直接写出 **DIAYN（Diversity is All You Need，Eysenbach, Gupta, Ibarz & Levine）** 的核心机制（另见 Gregor et al., 2016 的 *Variational Intrinsic Control*）：
- 用一个判别器网络 $D_\phi(z \mid \mathbf{s}) \approx p(z \mid \mathbf{s})$ 从智能体访问的状态 $\mathbf{s}$ 反向预测当前执行的技能 $z$；
- 给条件策略 $\pi(\mathbf{a} \mid \mathbf{s}, z)$ 喂入内在多样性奖励（奖励那些对其他技能 $z' \neq z$ 极不可能出现的状态）：

$$r(\mathbf{s}, z) = \log D_\phi(z \mid \mathbf{s}) - \log p(z) \qquad (\text{固定均匀先验 } p(z) \text{ 时常数项可略，简化为 } \log p(z \mid \mathbf{s}))$$

- 策略用标准最大熵 RL（如 SAC）最大化 $\sum_z \mathbb{E}_{\mathbf{s} \sim \pi(\mathbf{s} \mid z)}[r(\mathbf{s}, z)] + \mathcal{H}(\pi(\mathbf{a} \mid \mathbf{s}, z))$（加上动作熵项是为了让每个技能不仅目的地可区分，连到达路径也尽量多样平滑、不会退化成死板的单一动作）。

![[assets/lec23/slide_11.png]]

### Exact Connection to Mutual Information $I(z; \mathbf{s})$

为什么把判别器对数概率 $\log D_\phi(z \mid \mathbf{s})$ 当奖励，恰好就在最大化技能与状态的互信息 $I(z; \mathbf{s})$？把互信息按 $z$ 的方向展开，再塞入变分近似分布 $q_\phi(z \mid \mathbf{s}) = D_\phi(z \mid \mathbf{s})$：

$$\begin{aligned}
\mathcal{I}(z; \mathbf{s}) &= \mathcal{H}(z) - \mathcal{H}(z \mid \mathbf{s}) \\
&= \mathcal{H}(z) + \mathbb{E}_{z \sim p(z),\, \mathbf{s} \sim \pi(\mathbf{s} \mid z)}\!\left[\log p(z \mid \mathbf{s})\right] \\
&= \mathcal{H}(z) + \mathbb{E}_{z, \mathbf{s}}\!\left[\log q_\phi(z \mid \mathbf{s})\right] + \underbrace{\mathbb{E}_{\mathbf{s}}\!\left[D_{\mathrm{KL}}\!\big(p(z \mid \mathbf{s}) \,\|\, q_\phi(z \mid \mathbf{s})\big)\right]}_{\ge\, 0} \\
&\ge \underbrace{\mathcal{H}(z)}_{\text{由均匀先验 } p(z) \text{ 最大化}} + \underbrace{\mathbb{E}_{z, \mathbf{s}}\!\left[\log q_\phi(z \mid \mathbf{s})\right]}_{\text{交替训练 } q_\phi \text{ 与 } \pi \text{ 最大化}}
\end{aligned}$$

这是一个极其干净的变分下界！固定均匀先验 $p(z)$ 直接把 $\mathcal{H}(z)$ 顶到最大；外层交替用监督交叉熵训判别器 $q_\phi(z \mid \mathbf{s})$ 收紧下界，用 RL 训策略 $\pi(\mathbf{a}\mid\mathbf{s}, z)$ 推高下界。无需任何外部奖励，DIAYN 在 MuJoCo *HalfCheetah* 和 *Ant* 上自己学会了前跑、倒跑、翻跟头、跳步、劈叉等十几种截然不同的步态！

（注：Sergey 在 Slide 10 顺带提醒了一个概念辨析：**到达多样的目标状态 $\neq$ 执行多样的任务**——例如“原地后空翻”或“以不同步态慢跑”，单看终态位置根本区分不出来，此时要么把判别器输入换成状态序列/动力学特征，要么显式定义任务空间。）

## Goal Reaching as MI Maximization & Skew-Fit

现在把上面 DIAYN 的框图做一个**微小的改动**：把抽象的隐变量技能编号 $z$ 换成一个具象的**目标状态 $\mathbf{g} \in \mathcal{S}$**！策略变成目标条件策略 $\pi(\mathbf{a} \mid \mathbf{s}, \mathbf{g})$，互信息分解立刻变成：

$$\mathcal{I}(\mathbf{g}; \mathbf{s}) = \underbrace{\mathcal{H}(\mathbf{g})}_{\text{靠提出越来越多样化的目标来最大化!}} - \underbrace{\mathcal{H}(\mathbf{g} \mid \mathbf{s})}_{\text{靠 } \pi(\mathbf{a}\mid\mathbf{s}, \mathbf{g}) \text{ 精准到达目标来最小化}}$$

仔细盯住这两项，你会发现整件事豁然开朗：
- 最小化 $\mathcal{H}(\mathbf{g} \mid \mathbf{s})$（最大化 $\log p(\mathbf{g}\mid\mathbf{s})$）其实就是训练一个靠谱的**目标到达策略**（实战里经常把难估的 $\log p(\mathbf{g}\mid\mathbf{s})$ 直接替换成稀疏指示奖励 $r(\mathbf{s}, \mathbf{g}) = \delta(\mathbf{s} = \mathbf{g})$ 或 $\delta(\|\mathbf{s}-\mathbf{g}\| \le \epsilon)$，配合下一讲的 HER 训练）；
- 而真正精彩、决定探索能不能铺开全图的地方，在于**第一项 $\mathcal{H}(\mathbf{g})$——怎么不断提出新奇又可达的目标分布 $p_\psi(\mathbf{g})$？**

### Skew-Fit: Self-Supervised State-Covering Exploration (Pong et al., 2019)

如果只用历史见过的所有状态做标准 MLE 去拟合目标生成模型 $p_\psi(\mathbf{g})$（比如 VAE），智能体会陷入死循环：见过越多的地方生成概率越高，提出的目标永远挤在起点附近！

**Skew-Fit**（基于 RIG: *Visual RL with Imagined Goals*）用一行极简的加权最大似然打破了僵局：
1. 从当前目标生成模型采一个目标 $\mathbf{g} \sim p_\psi(\mathbf{g})$；
2. 用目标条件策略 $\pi(\mathbf{a} \mid \mathbf{s}, \mathbf{g})$ 尝试到达 $\mathbf{g}$，收集轨迹加入经验池；
3. 用收集的数据更新策略 $\pi$；
4. 用**逆密度加权的 MLE（Skewed MLE）**更新生成模型 $p_\psi(\mathbf{g})$，专门给**目前密度很低（罕见、处于探索前沿）的状态赋予更高权重**：

$$\psi \leftarrow \arg\max_\psi \mathbb{E}_{\mathbf{g} \sim \mathcal{D}}\!\left[w(\mathbf{g}) \log p_\psi(\mathbf{g})\right], \qquad w(\mathbf{g}) \propto p_\psi(\mathbf{g})^\alpha, \quad \alpha \in [-1, 0)$$

![[assets/lec23/slide_17.png]]

Skew-Fit 证明了一个非常漂亮的理论结果：**只要 $\alpha \in [-1, 0)$，每轮 Skew-Fit 更新都会严格提高目标分布的熵 $\mathcal{H}(p_\psi(\mathbf{g}))$**，在理想条件下会一步步把采样分布从角落推向整个可达状态空间上的**均匀分布**（实现无监督的 State Marginal Matching）！从右上角小图可以直观看到，最初样本全挤在障碍物左下角，经过 Skew 加权拟合后，高概率区不断往外缘推展，带着策略一步步绕过障碍物覆盖全图。

（注：回答 Slide 17 的黄色思考框——**Skew-Fit 有什么潜在缺陷？** 一是它强依赖生成密度模型 $p_\psi$ 的准确性，在高维图像里 VAE 极易在罕见区域产生不真实的“幻觉目标”，或把无关背景像素波动误判为低密度；二是强行采样极低密度边缘点，可能频繁提出当前策略还根本够不着的目标，导致探索效率下降。）

## Frontier Exploration Beyond Mutual Information: Go-Explore & Homer

除了基于互信息与密度加权的目标采样，文献中还有两类解决超长程稀疏探索的代表性范式（Slide 18）：

1. **Go-Explore（Ecoffet et al.）**：精准诊断了传统探索加成（如 RND、伪计数）在超长程迷宫里的两大顽疾：
   - **Detachment（脱离/遗忘）**：当智能体好不容易走到一个深层前沿房间、吃光了那里的探索加成后，如果没立刻触发外部奖励，价值函数就会“忘了”怎么回到这个前沿，探索进程彻底倒退；
   - **Derailment（脱轨）**：试图原路返回前沿时，策略自带的随机探索噪声极易在半路（比如跳骷髅时）把智能体抖死，根本活不到前沿再去探索。

   Go-Explore 用极其务实的“先返回、再探索（Go then Explore）”两阶段循环一举碾压了 *Montezuma's Revenge* 和 *Pitfall*：维护一个已访问状态网格档案（archive），优先按低访问次数/高潜力挑出前沿单元 $\to$ **不加探索噪声地直接回到该状态**（仿真器快照恢复，或用目标条件策略无噪声导航到位）$\to$ **到达前沿后再开启随机探索**拓展档案 $\to$ 最后把发现的高分示范轨迹通过模仿学习/Robustification 蒸馏成能扛随机环境的泛化策略。

2. **Homer（Misra et al. — Kinematic State Abstraction）**：面对高维复杂观测（Block MDP，像素里满是干扰噪声，但背后只有少量离散隐状态），Homer 交替执行“面向当前已知抽象状态的定向探索（policy cover）”与“对比式运动学状态抽象学习（把具有相同前后转移结构的观测归为同一个抽象状态）”，从而在理论上以多项式样本复杂度系统性地把整张未知图逐层点亮。

至此，探索与无监督技能发现已经为“一专多能”铺好了路——下一讲 [[24_Multi_Task_and_Hierarchical_RL]] 我们就正式把多个任务、目标条件策略、后继特征、分层架构与元强化学习（Meta-RL）串成完整的通用决策体系。
