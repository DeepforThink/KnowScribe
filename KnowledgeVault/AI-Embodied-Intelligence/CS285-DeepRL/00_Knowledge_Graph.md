---
title: "CS285 DeepRL Knowledge Relationship Graph"
tags:
  - knowscribe
  - knowledge-graph
  - moc
---

# CS285 DeepRL Knowledge Relationship Graph

Auto-generated cross-note knowledge graph (**25 notes**, **122 relationships**). Solid arrows (`-->`) denote curriculum order, bold arrows (`==>`) denote explicit cross-references, and dashed links (`-.-`) connect notes sharing core domain concepts. In Obsidian, open [[00_Knowledge_Graph.canvas]] for the draggable visual whiteboard.

## Concept & Curriculum Graph

```mermaid
flowchart LR
    subgraph G0["Foundations"]
        N01["Lecture 1: Introduction to Deep Rei…"]
        N02["Lecture 2: Behavioral Cloning & Dis…"]
        N03["Lecture 3: Modern Behavioral Clonin…"]
        N04["Lecture 4: Reinforcement Learning B…"]
    end
    subgraph G1["Core Methods"]
        N05["Lecture 5: Policy Gradients"]
        N06["Lecture 6: Actor-Critic (Policy Eva…"]
        N07["Lecture 7: Value-Based RL (Dynamic…"]
        N08["Lecture 8: Q-Learning in Practice (…"]
        N09["Lecture 9: Off-Policy Policy Gradie…"]
        N10["Lecture 10: Advanced Policy Gradien…"]
    end
    subgraph G2["Advanced Topics"]
        N11["Lecture 11: Variational Inference"]
        N12["Lecture 12: Variational Inference i…"]
        N13["Lecture 13: Control as Variational…"]
        N14["Lecture 14: RL with Sequences & LLM…"]
        N15["Lecture 15: Model-Based RL (Part 1:…"]
        N16["Lecture 16: Model-Based RL (Part 2:…"]
        N17["Lecture 17: Offline Reinforcement L…"]
        N18["Lecture 18: Offline Reinforcement L…"]
    end
    subgraph G3["Frontier & Synthesis"]
        N19["Lecture 19: Exploration"]
        N20["Lecture 20: Reinforcement Learning…"]
        N21["Lecture 21: Midterm Review (Part 1:…"]
        N22["Lecture 22: Midterm Review (Part 2:…"]
        N23["Lecture 23: Advanced Exploration an…"]
        N24["Lecture 24: Multi-Task, Goal-Condit…"]
        N25["Lecture 25: Challenges and Open Pro…"]
    end
    N01 ==> N02
    N02 ==> N01
    N02 ==> N03
    N03 ==> N02
    N03 ==> N04
    N04 ==> N03
    N04 ==> N05
    N05 ==> N04
    N05 ==> N06
    N06 ==> N05
    N06 ==> N07
    N07 ==> N06
    N07 ==> N08
    N08 ==> N07
    N08 ==> N09
    N09 ==> N08
    N09 ==> N10
    N10 ==> N09
    N10 ==> N11
    N11 ==> N10
    N11 ==> N12
    N11 ==> N05
    N11 ==> N13
    N12 ==> N11
    N12 ==> N13
    N12 ==> N03
    N12 ==> N14
    N13 ==> N12
    N13 ==> N14
    N13 ==> N11
    N14 ==> N13
    N14 ==> N15
    N14 ==> N05
    N14 ==> N02
    N14 ==> N10
    N14 ==> N12
    N15 ==> N14
    N15 ==> N16
    N15 ==> N17
    N15 ==> N19
    N16 ==> N15
    N16 ==> N17
    N16 ==> N02
    N17 ==> N16
    N17 ==> N18
    N17 ==> N15
    N18 ==> N17
    N18 ==> N19
    N19 ==> N18
    N19 ==> N20
    N20 ==> N19
    N20 ==> N21
    N20 ==> N22
    N21 ==> N20
    N21 ==> N22
    N22 ==> N21
    N22 ==> N23
    N22 ==> N19
    N22 ==> N20
    N23 ==> N22
    N23 ==> N24
    N24 ==> N23
    N24 ==> N25
    N25 ==> N24
    N01 --> N02
    N02 --> N03
    N03 --> N04
    N04 --> N05
    N05 --> N06
    N06 --> N07
    N07 --> N08
    N08 --> N09
    N09 --> N10
    N10 --> N11
    N11 --> N12
    N12 --> N13
    N13 --> N14
    N14 --> N15
    N15 --> N16
    N16 --> N17
    N17 --> N18
    N18 --> N19
    N19 --> N20
    N20 --> N21
    N21 --> N22
    N22 --> N23
    N23 --> N24
    N24 --> N25
    N01 -. "embodied-ai, learning" .- N25
    N01 -. "data, imitation" .- N12
    N02 -. "compounding, distributi…" .- N21
    N02 -. "divergence, from" .- N18
    N03 -. "action, flow" .- N18
    N04 -. "algorithm, implicit" .- N18
    N04 -. "convergence, horizon" .- N20
    N05 -. "advantage, baseline" .- N21
    N06 -. "actor, actor-critic" .- N21
    N06 -. "bias, buffer" .- N08
    N07 -. "contraction, convergence" .- N20
    N07 -. "actor, critic" .- N13
    N08 -. "function, gradient" .- N13
    N08 -. "gradient, learning" .- N16
    N09 -. "importance, policy" .- N21
    N10 -. "bound, closed" .- N18
    N10 -. "bound, from" .- N21
    N11 -. "classic, derivation" .- N14
    N12 -. "control, control-as-inf…" .- N22
    N12 -. "action, diffusion" .- N18
    N13 -. "backward, exact" .- N16
    N13 -. "actor, critic" .- N21
    N14 -. "baseline, closed" .- N18
    N14 -. "closed, exact" .- N16
    N15 -. "algorithm, mathcal" .- N18
    N16 -. "based, closed" .- N18
    N16 -. "based, learning" .- N22
    N17 -. "actor, critic" .- N21
    N18 -. "based, diffusion" .- N22
    N18 -. "actor, baseline" .- N21
    N19 -. "error, reinforcement-le…" .- N21
    N21 -. "equiv, from" .- N24
    N22 -. "based, control" .- N25
    N23 -. "control, reinforcement-…" .- N25
```

## Node Directory

| Node | Note | Group | Core Topics |
| :---: | :--- | :--- | :--- |
| `N01` | [[01_Introduction\|Lecture 1: Introduction to Deep Reinforcement Learning]] | Foundations | What Makes Reinforcement Learning Fundamentally Different? · Why Not Just Scale Up Imitation of Human Data? · The Bitter Lesson & The Single-Algorithm Hypothesis |
| `N02` | [[02_Behavioral_Cloning_Part1\|Lecture 2: Behavioral Cloning & Distributional Shift]] | Foundations | From Supervised Learning to Behavioral Cloning · Does Behavioral Cloning Actually Work? · Just How Bad Can Compounding Errors Be? ($O(\epsilon H^2)$ Proof) |
| `N03` | [[03_Behavioral_Cloning_Part2\|Lecture 3: Modern Behavioral Cloning (History, Causal Confusion, Flow Matching, Action Chunking & pi0)]] | Foundations | Non-Markovian Behavior, History & Causal Confusion · Multimodal Action Distributions · Action Chunking, $\pi_0$ & Scaling Data (`lec-3.pdf` Slides 16–32) |
| `N04` | [[04_RL_Basics\|Lecture 4: Reinforcement Learning Basics (MDPs, Value Functions & Algorithm Taxonomy)]] | Foundations | Markov Decision Processes (MDPs) · The Objective of RL: Finite vs. Infinite Horizon · Anatomy of an RL Algorithm |
| `N05` | [[05_Policy_Gradients\|Lecture 5: Policy Gradients]] | Core Methods | Direct Policy Differentiation & REINFORCE · Understanding Policy Gradients: Weighted MLE, Gaussians & POMDPs · Why Vanilla Policy Gradient Breaks: High Variance |
| `N06` | [[06_Actor_Critic\|Lecture 6: Actor-Critic (Policy Evaluation, TD Bootstrapping, GAE & Off-Policy Extensions)]] | Core Methods | Improving Policy Gradients with Value Functions · Policy Evaluation: Monte Carlo vs. TD Bootstrapping · Batch vs. Online Actor-Critic & Architecture Design |
| `N07` | [[07_Value_Based_RL\|Lecture 7: Value-Based RL (Dynamic Programming, Fitted Q-Iteration & Convergence Theory)]] | Core Methods | Actor-Critic Without the Actor · Policy Iteration & Value Iteration · Fitted Value Iteration & Why V-Iteration Needs Dynamics |
| `N08` | [[08_Q_Learning_in_Practice\|Lecture 8: Q-Learning in Practice (DQN, Target Networks, Double Q, Multi-Step & Continuous Actions)]] | Core Methods | Stabilizing Deep Q-Learning: Replay Buffer & Target Networks · Multi-Step Returns in Q-Learning · Overestimation Bias & Double Q-Learning |
| `N09` | [[09_Off_Policy_Policy_Gradients\|Lecture 9: Off-Policy Policy Gradients (Importance Sampling, Surrogate Objective & Performance Difference Lemma)]] | Core Methods | Importance Sampling & Exact Off-Policy Policy Gradient · First-Order State-Distribution Approximation & Surrogate Objective · Exact Proof of the Performance Difference Lemma |
| `N10` | [[10_Advanced_Policy_Gradients_TRPO_PPO\|Lecture 10: Advanced Policy Gradients (Trust Regions, Natural Policy Gradient, TRPO & PPO)]] | Core Methods | Policy Improvement Lower Bound: From TV Divergence to KL Constraint · Enforcing the KL Constraint: Dual Gradient Descent & PPO-Penalty · Natural Policy Gradient & The Fisher Information Matrix |
| `N11` | [[11_Variational_Inference\|Lecture 11: Variational Inference]] | Advanced Topics | Latent Variable Models & Why RL Needs Them · Intractability of Maximum Likelihood & Exact Posteriors · The Evidence Lower Bound (ELBO): Two Complete Derivations |
| `N12` | [[12_Variational_Inference_in_RL\|Lecture 12: Variational Inference in RL & Control as Inference]] | Advanced Topics | Generative Models in RL: VAEs, Diffusion & State-Space Models · Backward Messages & Soft Value Iteration · Policy Computation & Boltzmann Exploration |
| `N13` | [[13_Control_as_Inference\|Lecture 13: Control as Variational Inference, MaxEnt RL & Inverse RL]] | Advanced Topics | The Optimism Problem in Stochastic Dynamics · Fixing Optimism via Variational Inference: Deriving MaxEnt RL · Maximum Entropy RL Algorithms: Soft Q-Learning, Soft PG & SAC |
| `N14` | [[14_LLM_RL\|Lecture 14: RL with Sequences & LLMs (RLHF, GRPO & DPO)]] | Advanced Topics | Anatomy of LLM Training: Pre-training, SFT & RL Post-training · Formulating Autoregressive LLMs as MDPs · Policy Gradients for LLMs: PPO vs. GRPO |
| `N15` | [[15_Model_Based_RL_Part1\|Lecture 15: Model-Based RL (Part 1: Learned Simulators, Distributional Shift & Uncertainty)]] | Advanced Topics | Can We Learn a "Simulator"? The Notional MBRL Algorithm · Distributional Shift & Model Exploitation · Two Remedies: Trust Regions & Uncertainty-Aware Optimization |
| `N16` | [[16_Model_Based_RL_Part2\|Lecture 16: Model-Based RL (Part 2: Planning, MPC, Dyna/MBPO & Latent World Models)]] | Advanced Topics | Planning with Models: Open-Loop, Closed-Loop & MPC · Stochastic Optimization: Random Shooting, CEM, MPPI & PETS · Gradient-Based Trajectory Optimization: LQR & iLQR / DDP |
| `N17` | [[17_Offline_RL_Part1\|Lecture 17: Offline Reinforcement Learning (Part 1: Stitching, Distributional Shift & Policy Constraints)]] | Advanced Topics | What Is Offline RL, and How Can It Beat the Dataset? · The Fundamental Challenge: Counterfactual Queries & Distributional Shift · Where Distributional Shift Hits Every Off-Policy RL Method |
| `N18` | [[18_Offline_RL_Part2\|Lecture 18: Offline Reinforcement Learning (Part 2: AWAC, IQL, CQL, Flow Q-Learning & Offline MBRL)]] | Advanced Topics | Explicit Policy Constraints: BRAC & AC+BC (SAC+BC in HW5) · Implicit Policy Constraints: AWR & AWAC (Complete Derivation) · Implicit Q-Learning (IQL): Zero OOD Action Queries |
| `N19` | [[19_Exploration\|Lecture 19: Exploration]] | Frontier & Synthesis | The Exploration–Exploitation Dilemma & Tractability Spectrum · Multi-Armed Bandits: Regret, Optimism & Bayesian Perspectives · Scaling Optimism to Deep RL: Exploration Bonuses & Pseudo-Counts |
| `N20` | [[20_RL_Theory\|Lecture 20: Reinforcement Learning Theory]] | Frontier & Synthesis | Core Questions & Linear Algebra Identities · Warmup: Contraction Mapping & Convergence of Value Iteration · Sample Complexity Without Exploration (Model-Based Analysis) |
| `N21` | [[21_Midterm_Review_Part1\|Lecture 21: Midterm Review (Part 1: Imitation Learning, Policy Gradients & Actor-Critic)]] | Frontier & Synthesis | Part 1: Imitation Learning & The $O(\epsilon H^2)$ Unifying Bound · Part 2: Policy Gradients, Importance Sampling & PPO / TRPO · Part 3: Actor-Critic, GAE & Off-Policy Reparameterization |
| `N22` | [[22_Midterm_Review_Part2\|Lecture 22: Midterm Review (Part 2: Q-Learning, VI, Control as Inference, MBRL & Offline RL)]] | Frontier & Synthesis | Part 4: Q-Learning & Why Non-Tabular Value Fitting Diverges · Part 5: Variational Inference, VAEs & Diffusion / State-Space Models · Part 6: Control as Inference, SAC, Inverse RL & RLHF |
| `N23` | [[23_Advanced_Exploration_and_Skills\|Lecture 23: Advanced Exploration and Skill Learning]] | Frontier & Synthesis | Information Theory in RL: Coverage vs. Control Authority · Unsupervised Skill Discovery: DIAYN & Variational Mutual Information · Goal Reaching as MI Maximization & Skew-Fit |
| `N24` | [[24_Multi_Task_and_Hierarchical_RL\|Lecture 24: Multi-Task, Goal-Conditioned, Hierarchical & Meta-RL]] | Frontier & Synthesis | Multi-Task RL: Joint MDPs, Interference & Relabeling · Goal-Conditioned RL, HER & Value Geometry · Successor Representations, Successor Features & Contrastive RL |
| `N25` | [[25_Challenges_and_Open_Problems\|Lecture 25: Challenges and Open Problems in Deep RL]] | Frontier & Synthesis | Perspective 1: RL as an Engineering Tool (“Anything You Can Simulate, You Can Control”) · Perspective 2: RL and the Real World (Moravec’s Paradox & “Hard” Universes) · Perspective 3: RL as “Universal” Learning & Scaling Laws |
