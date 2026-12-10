---
title: "UC Berkeley CS 185/285: Deep Reinforcement Learning — Course Overview (Complete 25 Lectures)"
course_url: "https://rail.eecs.berkeley.edu/deeprlcourse/"
archive_url: "https://rail.eecs.berkeley.edu/deeprlcourse-sp26/"
instructor: "Sergey Levine"
tags:
  - cs285
  - reinforcement-learning
  - course-overview
  - complete-course
---

# UC Berkeley CS 185/285: Deep Reinforcement Learning (Spring 2026)

## 1. Official Course Resources (Auto-Discovered)

- **Main Course Website**: https://rail.eecs.berkeley.edu/deeprlcourse/
- **Spring 2026 Complete Archive (25 Slides + 5 HWs + 9 Discussion Sections)**: https://rail.eecs.berkeley.edu/deeprlcourse-sp26/
- **Official YouTube Playlist (Spring 2026, 1-to-1 aligned with `lec-1.pdf`–`lec-25.pdf`)**: https://www.youtube.com/playlist?list=PLKq1TCpsv3Y4
- **Companion Textbooks**: Sutton & Barto (*Reinforcement Learning: An Introduction*), Szepesvari, Bertsekas
- **Knowledge Relationship Graph**: [[00_Knowledge_Graph|Mermaid Concept & Prerequisite Graph]] · [[00_Knowledge_Graph.canvas|Obsidian Interactive Canvas]]

## 2. Full-Course Knowledge Evolution Map

```mermaid
flowchart TD
    L1["01 Introduction & Why Deep RL"] --> L2["02 Behavioral Cloning & O(eH^2) Shift"]
    L2 --> L3["03 Modern BC: Flow Matching, Chunking & pi0"]
    L3 --> L4["04 RL Basics: MDPs, Q/V & Taxonomy"]
    L4 --> L5["05 Policy Gradients (REINFORCE, Baselines)"]
    L5 --> L6["06 Actor-Critic & GAE"]
    L6 --> L7["07 Value-Based RL & Bellman Contraction"]
    L7 --> L8["08 Q-Learning in Practice (DQN, TD3, SAC)"]
    L5 --> L9["09 Off-Policy PG & Perf Diff Lemma"]
    L9 --> L10["10 Advanced PG: Natural Gradient, TRPO & PPO"]
    L6 --> L11["11 Variational Inference & VAEs"]
    L11 --> L12["12 VI in RL & Soft Bellman Messages"]
    L12 --> L13["13 Control as Inference, SAC & MaxEnt IRL"]
    L10 --> L14["14 LLM RL: PPO, GRPO, DPO & POMDPs"]
    L13 --> L14
    L4 --> L15["15 Model-Based RL 1: Exploitation & Ensembles"]
    L15 --> L16["16 Model-Based RL 2: MPC, LQR, MBPO & Dreamer"]
    L8 --> L17["17 Offline RL 1: OOD Shift & Stitching"]
    L17 --> L18["18 Offline RL 2: AWAC, IQL, CQL & FQL"]
    L8 --> L19["19 Exploration: UCB, Pseudo-counts & RND"]
    L7 --> L20["20 RL Theory: Simulation Lemma & Bounds"]
    L18 --> L21["21-22 Midterm Reviews (Cross-Topic Synthesis)"]
    L19 --> L23["23 Advanced Exploration & Skills (DIAYN, Go-Explore)"]
    L23 --> L24["24 Multi-Task, HER, SR, Hierarchical & Meta-RL"]
    L24 --> L25["25 Challenges & Open Problems"]
    classDef done fill:#2b5b84,color:#fff,stroke:#1b3b5a;
    class L1,L2,L3,L4,L5,L6,L7,L8,L9,L10,L11,L12,L13,L14,L15,L16,L17,L18,L19,L20,L21,L23,L24,L25 done;
```

## 3. Complete 25-Lecture Syllabus & Study Notes Index

| # | Module / Lecture Title | Official Spring 2026 Slides & Video | Companion Section / HW | Local Note |
| :-: | :--- | :--- | :--- | :--- |
| 01 | Introduction to Deep RL | [lec-1.pdf](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/slides/lec-1.pdf) · [Video](https://www.youtube.com/watch?v=DD8APgTEix4) | [Section 1](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/sections/section-1.pdf) | [[01_Introduction]] |
| 02 | Behavioral Cloning & Distributional Shift | [lec-2.pdf](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/slides/lec-2.pdf) · [Video](https://www.youtube.com/watch?v=yatA09E0J00) | [Sec 2-2](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/sections/section-2-2.pdf) · [HW1](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/homeworks/hw1.pdf) | [[02_Behavioral_Cloning_Part1]] |
| 03 | Modern BC: Flow Matching, Chunking & $\pi_0$ | [lec-3.pdf](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/slides/lec-3.pdf) · [Video](https://www.youtube.com/watch?v=AdiI3l2hZHI) | [HW1](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/homeworks/hw1.pdf) | [[03_Behavioral_Cloning_Part2]] |
| 04 | RL Basics (MDPs, Q/V & Taxonomy) | [lec-4.pdf](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/slides/lec-4.pdf) · [Video](https://www.youtube.com/watch?v=FcpIul7rAEE) | [Sec 2-1](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/sections/section-2-1.pdf) | [[04_RL_Basics]] |
| 05 | Policy Gradients (REINFORCE & Baselines) | [lec-5.pdf](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/slides/lec-5.pdf) · [Video](https://www.youtube.com/watch?v=S0D9REIVdg4) | [Sec 3](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/sections/section-3.pdf) · [HW2](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/homeworks/hw2.pdf) | [[05_Policy_Gradients]] |
| 06 | Actor-Critic & GAE | [lec-6.pdf](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/slides/lec-6.pdf) · [Video](https://www.youtube.com/watch?v=MzIWiNzrCvw) | [Sec 3](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/sections/section-3.pdf) · [HW3](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/homeworks/hw3.pdf) | [[06_Actor_Critic]] |
| 07 | Value-Based RL & Bellman Contraction | [lec-7.pdf](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/slides/lec-7.pdf) · [Video](https://www.youtube.com/watch?v=PCOyNjwyFvk) | [Sec 4](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/sections/section-4.pdf) | [[07_Value_Based_RL]] |
| 08 | Q-Learning in Practice (DQN, TD3, SAC) | [lec-8.pdf](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/slides/lec-8.pdf) · [Video](https://www.youtube.com/watch?v=lQaVa53pS-Q) | [Sec 4](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/sections/section-4.pdf) · [HW3](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/homeworks/hw3.pdf) | [[08_Q_Learning_in_Practice]] |
| 09 | Off-Policy Policy Gradients | [lec-9.pdf](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/slides/lec-9.pdf) · [Video](https://www.youtube.com/watch?v=xtZe3ulf6aM) | [Sec 5](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/sections/section-5.pdf) | [[09_Off_Policy_Policy_Gradients]] |
| 10 | Advanced Policy Gradients (TRPO & PPO) | [lec-10.pdf](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/slides/lec-10.pdf) · [Video](https://www.youtube.com/watch?v=m7IU5KBS4sw) | [Sec 5](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/sections/section-5.pdf) | [[10_Advanced_Policy_Gradients_TRPO_PPO]] |
| 11 | Variational Inference & VAEs | [lec-11.pdf](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/slides/lec-11.pdf) · [Video](https://www.youtube.com/watch?v=62V4ailxwEs) | [Sec 6](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/sections/section-6.pdf) | [[11_Variational_Inference]] |
| 12 | Variational Inference in RL | [lec-12.pdf](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/slides/lec-12.pdf) · [Video](https://www.youtube.com/watch?v=998Zp-fHniU) | [Sec 6](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/sections/section-6.pdf) | [[12_Variational_Inference_in_RL]] |
| 13 | Control as Inference, SAC & MaxEnt IRL | [lec-13.pdf](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/slides/lec-13.pdf) · [Video](https://www.youtube.com/watch?v=H4jYNHZy8GQ) | [Sec 7](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/sections/section-7.pdf) | [[13_Control_as_Inference]] |
| 14 | RL with Sequences & LLMs (GRPO & DPO) | [lec-14.pdf](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/slides/lec-14.pdf) · [Video](https://www.youtube.com/watch?v=dlpeF1--e0E) | [Sec 7](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/sections/section-7.pdf) · [HW4](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/homeworks/hw4.pdf) | [[14_LLM_RL]] |
| 15 | Model-Based RL Part 1 (Ensembles & Shift) | [lec-15.pdf](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/slides/lec-15.pdf) · [Video](https://www.youtube.com/watch?v=WRdDOzVNN8I) | [Sec 8](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/sections/section-8.pdf) | [[15_Model_Based_RL_Part1]] |
| 16 | Model-Based RL Part 2 (MPC, LQR, MBPO, Dreamer) | [lec-16.pdf](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/slides/lec-16.pdf) · [Video](https://www.youtube.com/watch?v=fgSHHNhoLDs) | [Sec 8](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/sections/section-8.pdf) | [[16_Model_Based_RL_Part2]] |
| 17 | Offline RL Part 1 (OOD Shift & Stitching) | [lec-17.pdf](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/slides/lec-17.pdf) · [Video](https://www.youtube.com/watch?v=u2Ug046R0xk) | [Sec 9](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/sections/section-9.pdf) · [HW5](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/homeworks/hw5.pdf) | [[17_Offline_RL_Part1]] |
| 18 | Offline RL Part 2 (AWAC, IQL, CQL & FQL) | [lec-18.pdf](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/slides/lec-18.pdf) · [Video](https://www.youtube.com/watch?v=XVwSLpXEFjE) | [Sec 9](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/sections/section-9.pdf) · [HW5](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/homeworks/hw5.pdf) | [[18_Offline_RL_Part2]] |
| 19 | Exploration (UCB, Pseudo-counts & RND) | [lec-19.pdf](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/slides/lec-19.pdf) · [Video](https://www.youtube.com/watch?v=tHq2gcdtumQ) | — | [[19_Exploration]] |
| 20 | RL Theory (Simulation Lemma & Bounds) | [lec-20.pdf](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/slides/lec-20.pdf) · [Video](https://www.youtube.com/watch?v=Z0X7SKKE2VI) | — | [[20_RL_Theory]] |
| 21 | Midterm Review Part 1 (BC, PG, AC, TRPO/PPO) | [lec-21.pdf](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/slides/lec-21.pdf) · [Video](https://www.youtube.com/watch?v=I_GE9_LBAPI) | — | [[21_Midterm_Review_Part1]] |
| 22 | Midterm Review Part 2 (Q, VI, MaxEnt, MBRL, Offline) | [lec-22.pdf](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/slides/lec-22.pdf) · [Video](https://www.youtube.com/watch?v=HNEJYMVFRMs) | — | [[22_Midterm_Review_Part2]] |
| 23 | Advanced Exploration & Skill Learning | [lec-23.pdf](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/slides/lec-23.pdf) · [Video](https://www.youtube.com/watch?v=O5jPvCAPytI) | — | [[23_Advanced_Exploration_and_Skills]] |
| 24 | Multi-Task, Hierarchical & Meta-RL | [lec-24.pdf](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/slides/lec-24.pdf) · [Video](https://www.youtube.com/watch?v=zSJ7vDBWkPk) | — | [[24_Multi_Task_and_Hierarchical_RL]] |
| 25 | Challenges and Open Problems | [lec-25.pdf](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/slides/lec-25.pdf) · [Video](https://www.youtube.com/watch?v=TjnD0sY4e0Y) | — | [[25_Challenges_and_Open_Problems]] |

## 4. Unified Full-Course Notation Table (Synced with `course_memory.json`)

| Symbol | Meaning | First Introduced |
| :---: | :--- | :---: |
| $\mathbf{s}_t, \mathbf{a}_t, \mathbf{o}_t$ | Markov state, action, and partial observation at time step $t$ | Lec 02 / 04 |
| $\pi_\theta(\mathbf{a}_t \mid \mathbf{s}_t),\; \pi_\beta$ | Learned policy and data-collection behavior policy | Lec 02 / 17 |
| $D_{\mathrm{TV}}(p,q),\; D_{\mathrm{KL}}(p\|q)$ | Total Variation divergence and KL divergence (linked via Pinsker's inequality) | Lec 02 / 10 |
| $v_\theta(\mathbf{o}_t, \mathbf{a}_{t,\tau}, \tau),\; \mathbf{a}_{t:t+K}$ | Flow Matching velocity field and action chunk of length $K$ | Lec 03 |
| $\mathcal{M}=\{\mathcal{S},\mathcal{A},\mathcal{T},r\},\; \tau,\; \bar{\mu}$ | MDP tuple, trajectory, and infinite-horizon stationary distribution | Lec 04 |
| $Q^\pi(\mathbf{s},\mathbf{a}),\; V^\pi(\mathbf{s}),\; A^\pi(\mathbf{s},\mathbf{a})$ | Action-value, state-value, and advantage $Q^\pi - V^\pi$ | Lec 04 / 06 |
| $\delta_t,\; \hat{A}^{\mathrm{GAE}}_t,\; \lambda$ | 1-step TD error $r_t+\gamma \hat{V}_{t+1}-\hat{V}_t$ and GAE exponential trace parameter | Lec 06 |
| $\mathcal{B},\; \Pi\mathcal{B}$ | Bellman optimality operator ($\ell_\infty$ $\gamma$-contraction) and projected deep Bellman operator (non-contraction) | Lec 07 / 20 |
| $\mathbf{F}(\theta),\; r_t(\theta)$ | Fisher Information Matrix and PPO probability ratio $\pi_\theta/\pi_{\theta_{\mathrm{old}}}$ | Lec 09 / 10 |
| $\mathcal{L}_{\mathrm{ELBO}},\; q_\phi(\mathbf{z}\mid \mathbf{x})$ | Evidence Lower Bound and amortized variational encoder | Lec 11 |
| $\mathcal{O}_t,\; \beta_t,\; \alpha_t,\; \mathcal{H}(\pi)$ | Binary optimality variable, backward/forward inference messages, and policy entropy | Lec 12 / 13 |
| $\pi_{\mathrm{ref}},\; \hat{k}_3,\; A_{i,j}$ | Reference LLM policy, Schulman $k_3$ KL estimator, and GRPO group-normalized advantage | Lec 14 |
| $\hat{f}_\phi(\mathbf{s}_t,\mathbf{a}_t),\; \mathbf{K}_t,\; \mathbf{V}_t$ | Learned dynamics model and LQR backward Riccati feedback gains / value matrices | Lec 15 / 16 |
| $\ell_2^\tau,\; \mathcal{R}_{\mathrm{CQL}}$ | IQL asymmetric expectile loss and CQL conservative OOD Q-value regularizer | Lec 18 |
| $\mathrm{Reg}(H),\; \hat{N}(\mathbf{s}),\; I(\mathbf{s}; z)$ | Cumulative bandit regret, pseudo-count, and DIAYN skill mutual information | Lec 19 / 23 |
| $\mu^\pi(\mathbf{s}),\; \psi^\pi(\mathbf{s},\mathbf{a})$ | Discounted state occupancy / Successor Representation and Successor Features | Lec 24 |
