---
title: "Lecture 3: Modern Behavioral Cloning (History, Causal Confusion, Flow Matching, Action Chunking & pi0)"
course: "UC Berkeley CS 185/285: Deep Reinforcement Learning (Spring 2026)"
instructor: "Sergey Levine"
sources:
  - "Official Slides (Spring 2026): https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/slides/lec-3.pdf"
  - "Official Video (Spring 2026, 100% spoken transcript aligned): https://www.youtube.com/watch?v=AdiI3l2hZHI"
tags:
  - cs285
  - embodied-ai
  - causal-confusion
  - flow-matching
  - action-chunking
  - pi0
---

# Lecture 3: Modern Behavioral Cloning (Flow Matching, Action Chunking & Pre-training)

Course Hub: [[00_CS285_Course_Overview]] · Prev: [[02_Behavioral_Cloning_Part1]] · Next: [[04_RL_Basics]]

上一讲我们证明了朴素 Behavioral Cloning 的最坏误差是 $O(\epsilon H^2)$。虽然理论上只有 DAgger 这类在线交互算法才能可证明地消除分布偏移，但实战中人们还是极度偏爱纯离线 BC——因为它简单、可扩展。退一步想，只要把前面的分布内误差 $\epsilon$ 压到极小，哪怕乘上 $H^2$ 也未必灾难。这一讲的核心就是：**为什么我们常常连专家数据本身都拟合不好（$\epsilon$ 很大）？以及现代具身智能究竟靠哪些建模与数据手法把 BC 做成了主力范式。**

## Non-Markovian Behavior, History & Causal Confusion

在全可观测、满足 Markov property 的环境里，理论上一定存在一个只看当前状态 $\mathbf{s}_t$ 的最优确定性策略（Sergey 在课堂 Q&A 里特意补了一个严谨前提：这个状态不仅要满足 Markov 性，还得对控制任务**充分**——比如把所有状态都定义为常数 $0$，它当然满足 Markov 性，但对开车毫无用处）。

但**人类示范者几乎从来不是无记忆的马尔可夫策略**。除了“人不够理性”之外，更根本的原因是**有限理性（bounded rationality）**：人的大脑不可能每一帧都重启一遍、单靠眼前这一张静态画面从零算出最优动作；你在脑子里维护着一段内部状态（比如几秒前有人突然加塞，哪怕当前画面里他已经并到前面、其实已经安全了，你还是会下意识轻打一下方向盘）。如果策略只吃单帧 $\mathbf{o}_t$，看到同样画面却出现不同动作，拟合误差 $\epsilon$ 就下不去。

用序列模型吃进历史帧（比如每帧过一个共享权重的 ViT 编成 token，拼成长序列送进 Transformer，类似 LLM 把历史 token 拼起来预测下一个 token——Sergey 点了一句很透彻的话：**LLM 的 SFT 本质上就是带历史窗口的 Behavioral Cloning**）在实现上并不难。但加了历史之后，实战里反而经常**越加越差**，原因有两层：

第一，**历史窗口会急剧放大 Distributional Shift**。Sergey 课上举了一个极妙的极端反例：*“如果你闭着眼睛开车，眼前永远是一张黑图，那无论你犯什么错，输入分布永远不变——分布偏移就神奇地消失了（当然你现在看不见路）。”* 反过来，看得越多，进入分布外（OOD）的方式就越多。不加历史时，只要**当前这一帧**在分布内就行；加了历史后，**整段历史序列**都必须在分布内——哪怕你刚才犯了个小错且已经成功修正回正常车道，那个“小错+修正”的片段依然留在 Transformer 的历史上下文里，让你一直继续为已经修好的错误买单。

第二，更隐蔽的是 **Causal Confusion（因果混淆，de Haan et al.）**。假设车内仪表盘上有个刹车指示灯，只要踩刹车灯就亮。由于一次刹车通常会连续踩 50 个时间步，在训练数据里 50 帧中有 49 帧都满足“上一帧灯亮 $\Rightarrow$ 这一帧继续踩刹车”。纯统计模型分不清因果方向，发现“看刹车灯”比“看路上有无行人”相关性强得多，于是学会盯着灯踩刹车——结果真上路只要停过一次车，就永远锁死在原地。

（注：Sergey 特意说明，“仪表盘刹车灯”是编的，但**现实自动驾驶里这事 100% 真发生过**：真车踩刹车时**引擎盖会物理微微前倾**，用历史帧做 BC 的自动驾驶模型经常不知不觉学成一个“引擎盖下倾检测器”，一看见车头低了就继续猛踩刹车！这时候把某部分信息藏起来，策略反而变好了。）

**课堂思考题：DAgger 能不能解决 Causal Confusion？**
课上有同学觉得不行（因为行人还在那儿，人类一样踩刹车），另一位同学反驳说当没有行人、只有灯误亮时人类不会踩刹车。Sergey 给的结论很干脆：**理论上一定能解决**，因为因果混淆本质上是分布偏移的特例，而 DAgger 渐近消除分布偏移；只是在病态情况下（49/50 帧都带虚假相关性），它可能要一点一点把错误状态磨掉，收敛得非常慢。而在离线场景下，完全根除因果混淆至今仍是开放问题，工程上常用的缓解手段包括对历史帧做时间降采样（别把太近的上一帧直接喂进去）或加信息瓶颈（如后面会讲的 VIB）。

## Multimodal Action Distributions

注意这里的 **multimodal（多峰分布）** 和多模态大模型（视觉+语言）不是一回事，指的是同一状态下存在多个同样合理的动作模式——比如面对一棵树，人类示范一半向左绕、一半向右绕。

离散动作空间（左/右/直）完全不怕多峰，Softmax 轻轻松松输出 50% 左、50% 右、0% 直；但连续动作如果用单峰高斯分布（等价于 MSE 回归），模型为了最小化平方误差，会把左右平均一下——**一头撞上树**。主流解法分两条路线：

### 1. Autoregressive Discretization（高维动作的自回归离散化）

既然 Softmax 能表达任意多峰，能不能把连续动作直接切桶（discretize）？1D 动作切 10 个桶极其好用，但到了 56 自由度的人形机器人，联合切桶是 $10^{56}$ 个格子，显存直接炸掉。

如果偷懒把 56 维各自独立输出一个 10 维 Softmax（总数降成 $10 \times 56$），为什么还是不行？**因为动作各维度之间存在强协方差（covary）**。比如高速变道：左侧是快车道（向左+加速），右侧是慢车道（向右+减速）；独立采样两个头，很可能随机拼出“向右并入慢车道同时猛踩油门”这种灾难组合。

解决办法就是 **自回归离散化**：按概率链式法则把联合分布拆开，用一个 Transformer 逐维解码——先给定观测 $\mathbf{o}_t$ 预测并**采样**第 1 维 $a_{t,0}$，再把采样出来的 $a_{t,0}$ 喂回输入去预测 $a_{t,1}$，再依次预测 $a_{t,2}$……

> [!tip] Crucial Q&A Detail: Pass the Sample, NOT the Probabilities
> 课上有同学追问：“传给下一步预测 $a_{t,1}$ 时，传的是 $a_{t,0}$ 的概率分布还是采样出来的具体值？” Sergey 强调：**必须传采样值（sample）！** 概率分布是模型自己算出来的，传回去携带的额外信息量为零；模型真正不知道的，是“掷完骰子后刚才到底抽中了向左还是向右”。
> （至于维度的解码顺序本身是任意的；代价则是自回归解码较慢，不适合 1 kHz 的高速无人机底层控制。）

### 2. Continuous Generative Policies: Flow Matching

如果不想切桶、想直接在连续空间表达任意多峰分布，现代主流方法（VAE、Normalizing Flows、Diffusion、Flow Matching）共享同一个直觉：**既然让网络直接输出多个峰很别扭，那就还是让它只输出一个动作，但额外喂给它一个随机噪声输入**——不同噪声样本负责路由到不同动作模态（比如噪声落左边就左绕，落右边就右绕）。难点在于：如果直接往普通高斯网络里塞噪声，网络完全有理由无视这个噪声，所以必须专门设计训练方式迫使它利用噪声。

Sergey 讲了一句非常大白话的总结：**Diffusion / Flow Matching 的全部直觉就是——把噪声变成狗很难，但把狗加噪变成纯噪声极其容易；所以反过来训练网络“撤销加噪”就行了。** Flow Matching 并不是比 Diffusion 更强，而是去掉了 Diffusion 一堆繁琐的加噪调度技巧，代码量砍掉一大截（也是 CS 285 HW1 要求手写的方法）。

注意一个极易混淆的概念：**Flow Matching 里的“时间” $\tau \in [0, 1]$ 不是物理时间 $t$**，而是生成模型内部的去噪积分进度——每走一步物理时间 $t$，都要从 $\tau=0$ 到 $\tau=1$ 完整跑一遍这个内部生成过程。

**推理（采样）过程**：先从标准高斯 $\mathbf{a}_{t,0} \sim \mathcal{N}(0, \mathbf{I})$ 采一个噪声，再用前向欧拉积分（如步长 $\Delta\tau = 0.1$，走 10 步）沿学出来的速度场 $v_\theta$ 一步步推到 $\tau=1$：

$$\mathbf{a}_{t,\tau+\Delta\tau} = \mathbf{a}_{t,\tau} + \Delta\tau \cdot v_\theta(\mathbf{o}_t, \mathbf{a}_{t,\tau}, \tau)$$

**训练过程**：训练时我们并不知道哪个噪声该配哪个专家动作，Flow Matching 的核心 trick 是**彻底随机配对**——从数据集取 $(\mathbf{o}_t, \mathbf{a}_t)$，随机采噪声 $\mathbf{a}_{t,0} \sim \mathcal{N}(0, \mathbf{I})$ 和进度 $\tau \sim \mathcal{U}(0, 1)$，在两者之间做直线线性插值，并直接用直线方向 $\mathbf{a}_t - \mathbf{a}_{t,0}$ 当作目标速度做 MSE 监督：

$$\mathbf{a}_{t,\tau} = \tau \mathbf{a}_t + (1 - \tau)\mathbf{a}_{t,0}, \qquad \mathcal{L}(\theta) = \sum_{j=1}^{B} \left\| v_\theta\!\left(\mathbf{o}_t^{(j)}, \mathbf{a}_{t,\tau}^{(j)}, \tau^{(j)}\right) - \left(\mathbf{a}_t^{(j)} - \mathbf{a}_{t,0}^{(j)}\right) \right\|^2$$

（注：`lec-3.pdf` Slide 15 的第 2 步更新式里把减号笔误写成了加号 $\theta \leftarrow \theta + \alpha \nabla_\theta \mathcal{L}$，最小化 MSE 实际是梯度下降 $\theta \leftarrow \theta - \alpha \nabla_\theta \mathcal{L}$。）

![[assets/lec03/slide_15.png]]

**为什么这种“乱配对”居然能 work？（Spring 2026 现场板书直觉）**
刚看到这个算法一定会觉得不对劲：既然噪声 $\mathbf{a}_{t,0}$ 是随便抽的，同一个中间点既可能被“去左边模态的直线”穿过，又可能被“去右边模态的直线”穿过，监督信号明明自相矛盾啊！

Sergey 在黑板上画出两个模态的直线锥体解释道：在靠近噪声端（$\tau$ 较小）的重叠区，矛盾的直线速度确实会被 MSE 平均掉（比如向左和向右平均成直行）；**但越往数据端（$\tau \to 1$）走，通往不同模态的锥形区域就自然分开了**。于是模型把无数条互相矛盾的**直线**监督信号，平均并融合成了一个**单一、光滑、先直行后分叉的弯曲向量场**！积分沿着这条弯路走，依然能把高斯分布严丝合缝地劈成左、右两个真实动作模态。

（另外，课上同学问到为什么噪声维度必须等于目标维度——因为欧拉积分要把速度直接加到样本上，维度必须对齐；这也顺带暴露了 Diffusion/Flow Matching 的一个特点：噪声并没有把高维数据压缩到低维语义因子上，所以它们**极擅长生成，但不擅长表征学习**。）

## Action Chunking, $\pi_0$ & Scaling Data (`lec-3.pdf` Slides 16–32)

*(注：Spring 2026 课堂视频 `AdiI3l2hZHI` 讲到 Slide 15 下课，下面关于积分步数、ReFlow 蒸馏、Action Chunking 与预训练的课堂讲解衔接在 **Spring 2026 Lecture 4 视频 `FcpIul7rAEE` 的前 25 分钟**，对应 `lec-3.pdf` Slides 16–32。)*

在 Flow Matching 推理时，欧拉积分到底该走多少步？Sergey 给了一个非常实用的经验法则：**动作生成通常 10 步就够，图像生成大概需要 100 步**（因为轨迹弯不弯取决于目标分布有多复杂——特殊地，如果目标分布是一个 Dirac delta 或同一个高斯，向量场就是严格直线，1 步即可一步到位）。如果连 10 步都嫌慢，还可以用 **ReFlow（蒸馏）**：先拿训好的 Flow Matching 用高成本精细积分采出一批高质量 `(noise, action)` 配对，再训练一个新网络从噪声 1 步直出动作。

在机器人操作里，还有一个 Sergey 戏称为“模仿学习界神秘超级英雄”的技巧叫 **Action Chunking（动作分块，Diffusion Policy / ACT, Chi et al. 2024）**——他在 2026 课上非常坦诚地说：*“很多人声称自己知道它为什么这么有效，但老实说，至今没人完全搞懂。”* 它特别适合 **10～100 Hz 的高频连续物理控制**（如机械臂操作、无人机；不适合 LLM 或 Atari 离散游戏）。不再每帧单步采样 $\mathbf{a}_t \sim \pi_\theta(\mathbf{a}_t \mid \mathbf{o}_t)$，而是一次性联合预测未来连续 $K$ 步（如 10～50 步）动作块：

$$\mathbf{a}_{t:t+K} \sim \pi_\theta(\mathbf{a}_{t:t+K} \mid \mathbf{o}_t)$$

执行时可以开环一口气跑完这 $K$ 步，或跑前一小段再重新观测（Sergey 特别提醒：**千万别预测了 50 步却每次只执行第 1 步**，那样就失去 chunking 的核心收益了）。

![[assets/lec03/slide_16.png]]

从直觉上看，它几乎一箭三雕：把有效决策步长缩短为 $H/K$（压低 $O(\epsilon H^2)$ 的平方累积）、提供更丰富的多步训练信号、缓解非马尔可夫停顿和因果混淆，并且让 Flow Matching 在整段 $K$ 步内锁死同一个模态，避免每步独立采样导致机械臂在“左绕/右绕”间疯狂抽搐。

把 **预训练 VLM + Flow Matching + Action Chunking** 全部拼在一起，就是具身基础模型 **$\pi_0$** 的核心结构：底座用预训练 VLM（SigLIP 400M + Gemma 2.6B）读入 1～3 路图像和语言指令（如 `"fold shirt"`），右侧 300M 的 Action Expert 通过注意力读取 VLM 内部特征，输入当前关节角 $q_t$ 与噪声，用 Flow Matching 一次性去噪吐出未来约 50 步的动作块，跨单臂、双臂和移动操作机器人统一训练：

![[assets/lec03/slide_18.png]]

最后回到数据分布的矛盾——我们既想让模型见过大量糟糕/偏离局面（懂纠偏，控制论里的本质叫 **feedback**），又不想教它主动犯错。早期做法是在采集里保留一点点适度的波动（刚好让模型见到小失误后怎么拉回来，又不至于演变成灾难）；而大规模时代的解法直接对齐了 LLM 的 **Pre-training + Post-training 两阶段范式**：先用上万小时“宽但糙”的跨任务数据做预训练，让底座见多识广，再用窄而高质量的专家数据做 SFT 收束行为。

如果再进一步把目标也作为条件输入（**Multi-Task / Goal-Conditioned BC**, $\pi_\theta(\mathbf{a}_t \mid \mathbf{o}_t, \mathbf{g})$），好处不只是“能用更多数据”——Sergey 在 2026 课上点出了一个更微妙的原因：**开往不同目的地的多任务示范天然拥有宽得多的状态覆盖面（state coverage）**，模型因此见过了各种偏离路径后的状态，纠偏能力会显著强于单任务 BC；甚至还能从随机策略瞎逛采出来的失败轨迹里，把最终到达的状态事后重标记成目标 $\mathbf{g}$ 来学习（如 GNM 通用导航模型）。

不过无论模型多强、数据多宽，只要停留在模仿学习里，策略就依然受限于数据里出现过的行为上限。要让智能体自己通过试错去主动最大化长期回报，下一讲 [[04_RL_Basics]] 正式进入强化学习的形式化框架。
