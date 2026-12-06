---
title: "UC Berkeley CS 185/285: Deep Reinforcement Learning — Course Overview"
course_url: "https://rail.eecs.berkeley.edu/deeprlcourse/"
archive_url: "https://rail.eecs.berkeley.edu/deeprlcourse-sp26/"
instructor: "Sergey Levine"
tags:
  - cs285
  - reinforcement-learning
  - course-overview
---

# UC Berkeley CS 185/285: Deep Reinforcement Learning

## 1. Official Course Resources (Auto-Discovered)

- **Main Course Website**: https://rail.eecs.berkeley.edu/deeprlcourse/
- **Spring 2026 Full Archive (25 Slides + 5 HWs + 9 Discussion Sections)**: https://rail.eecs.berkeley.edu/deeprlcourse-sp26/
- **Official YouTube Playlists**:
  - **Spring 2026 Complete Recordings (25 Lectures + 2 Guest Lectures, 1-to-1 aligned with `lec-1.pdf`–`lec-25.pdf`)**: https://www.youtube.com/playlist?list=PLKq1TCpsv3Y4
  - Fall 2023 Archive Recordings (for reference only — does not include Spring 2026 Lecture 3 Flow Matching / $\pi_0$): https://www.youtube.com/playlist?list=PL_iWQOsE6TfVYGEGiAOMaOzzv41Jfm_Ps
- **Companion Textbooks**: Sutton & Barto (*Reinforcement Learning: An Introduction*), Szepesvari, Bertsekas

## 2. Knowledge Evolution Map

```mermaid
flowchart TD
    L1["Lecture 1: Introduction & Why Deep RL"] --> L2["Lecture 2: Behavioral Cloning & O(eH^2) Shift"]
    L2 --> L3["Lecture 3: Flow Matching, Action Chunking & pi0"]
    L3 --> L4["Lecture 4: MDPs, Value/Q Functions & Taxonomy"]
    L4 --> L5["Lecture 5: Policy Gradients (REINFORCE, Causality, Baselines)"]
    L5 --> L6["Lecture 6: Actor-Critic & GAE"]
    L5 --> L9["Lectures 9-10: Advanced Policy Gradients (TRPO, PPO)"]
    L4 --> L7["Lectures 7-8: Value-Based RL (DQN, Q-Learning)"]
    L6 --> L11["Lectures 11-13: Variational Inference & Control as Inference"]
    L9 --> L14["Lecture 14: LLM RL (RLHF / GRPO)"]
    L4 --> L15["Lectures 15-16: Model-Based RL"]
    L7 --> L17["Lectures 17-18: Offline RL"]
    style L1 fill:#2b5b84,color:#fff,stroke:#1b3b5a
    style L2 fill:#2b5b84,color:#fff,stroke:#1b3b5a
    style L3 fill:#2b5b84,color:#fff,stroke:#1b3b5a
    style L4 fill:#2b5b84,color:#fff,stroke:#1b3b5a
    style L5 fill:#2b5b84,color:#fff,stroke:#1b3b5a
```

## 3. Syllabus & Study Notes Index

| # | Lecture Title | Official Spring 2026 Slides & Video | Companion Section / HW | Local Note |
| :-: | :--- | :--- | :--- | :--- |
| **01** | **Introduction** | [lec-1.pdf](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/slides/lec-1.pdf) · [Video (sp26)](https://www.youtube.com/watch?v=DD8APgTEix4) | [Section 1: PyTorch](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/sections/section-1.pdf) | **[[01_Introduction]]** |
| **02** | **Behavioral Cloning (Part 1)** | [lec-2.pdf](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/slides/lec-2.pdf) · [Video (sp26)](https://www.youtube.com/watch?v=yatA09E0J00) | [Section 2-2](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/sections/section-2-2.pdf) · [HW1](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/homeworks/hw1.pdf) | **[[02_Behavioral_Cloning_Part1]]** |
| **03** | **Modern Behavioral Cloning (Part 2)** | [lec-3.pdf](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/slides/lec-3.pdf) · [Video (sp26)](https://www.youtube.com/watch?v=AdiI3l2hZHI) | Flow Matching, Chunking, $\pi_0$, GCBC | **[[03_Behavioral_Cloning_Part2]]** |
| **04** | **RL Basics** | [lec-4.pdf](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/slides/lec-4.pdf) · [Video (sp26)](https://www.youtube.com/watch?v=FcpIul7rAEE) | [Section 2-1](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/sections/section-2-1.pdf) | **[[04_RL_Basics]]** |
| **05** | **Policy Gradients** | [lec-5.pdf](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/slides/lec-5.pdf) · [Video (sp26)](https://www.youtube.com/watch?v=S0D9REIVdg4) | [Section 3](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/sections/section-3.pdf) · [HW2](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/homeworks/hw2.pdf) | **[[05_Policy_Gradients]]** |
| 06 | Actor Critic | [lec-6.pdf](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/slides/lec-6.pdf) | [Section 3](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/sections/section-3.pdf) · [HW3](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/homeworks/hw3.pdf) | Pending |
| 07 | Value-Based RL | [lec-7.pdf](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/slides/lec-7.pdf) | [Section 4: DQN & SAC](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/sections/section-4.pdf) | Pending |
| 08 | Q-learning in Practice | [lec-8.pdf](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/slides/lec-8.pdf) | [HW3](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/homeworks/hw3.pdf) | Pending |
| 09-10 | Advanced Policy Gradients (TRPO / PPO) | [lec-9](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/slides/lec-9.pdf) · [lec-10](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/slides/lec-10.pdf) | [Section 5](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/sections/section-5.pdf) | Pending |
| 11-13 | Variational Inference & Control as Inference | [lec-11](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/slides/lec-11.pdf) – [13](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/slides/lec-13.pdf) | [Section 6](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/sections/section-6.pdf) | Pending |
| 14 | LLM RL | [lec-14.pdf](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/slides/lec-14.pdf) | [Section 7](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/sections/section-7.pdf) · [HW4](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/homeworks/hw4.pdf) | Pending |
| 15-18 | Model-Based RL & Offline RL | [lec-15](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/slides/lec-15.pdf) – [18](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/slides/lec-18.pdf) | [Section 8](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/sections/section-8.pdf) · [Section 9](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/sections/section-9.pdf) · [HW5](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/homeworks/hw5.pdf) | Pending |
| 19-25 | Exploration, RL Theory, Multi-task RL & Open Problems | [lec-19](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/slides/lec-19.pdf) – [25](https://rail.eecs.berkeley.edu/deeprlcourse-sp26/static/slides/lec-25.pdf) | Course Archive | Pending |

## 4. Unified Notation Table (Synced with `course_memory.json`)

| Symbol | Meaning |
| :---: | :--- |
| $\mathbf{s}_t, \mathbf{a}_t, \mathbf{o}_t$ | Markov state, action, and partial observation at time step $t$ |
| $\pi_\theta(\mathbf{a}_t \mid \mathbf{s}_t)$ / $\pi_\theta(\mathbf{a}_t \mid \mathbf{o}_t)$ | Stochastic (or deterministic special-case) policy parameterized by $\theta$ |
| $p_{\text{data}}(\mathbf{o}_t)$ vs $p_{\pi_\theta}(\mathbf{o}_t)$ | Expert training distribution vs policy-induced test distribution (source of $O(\epsilon H^2)$ shift) |
| $D_{\mathrm{TV}}(p, q)$ | Total Variation divergence $\frac{1}{2}\sum_x \|p(x)-q(x)\|$ |
| $v_\theta(\mathbf{o}_t, \mathbf{a}_{t,\tau}, \tau)$ | Flow Matching velocity field mapping noise $\mathbf{a}_{t,0}$ to expert action $\mathbf{a}_t$ |
| $\mathcal{M} = \{\mathcal{S}, \mathcal{A}, \mathcal{T}, r\}$ | Markov Decision Process (state space, action space, transition tensor, reward) |
| $\tau = (\mathbf{s}_1, \mathbf{a}_1, \dots, \mathbf{s}_H, \mathbf{a}_H)$ | Finite-horizon trajectory of length $H$ |
| $Q^\pi(\mathbf{s}_t, \mathbf{a}_t),\; V^\pi(\mathbf{s}_t)$ | State-action value function and state value function under policy $\pi$ |
| $\bar{\mu} = \mathcal{T}_\theta \bar{\mu}$ | Infinite-horizon stationary state-action distribution (eigenvector of $\mathcal{T}_\theta$ with eigenvalue $1$) |
| $\hat{Q}_t^{(i)},\; b(\mathbf{s}_t),\; \mathbf{F}$ | Single-sample reward-to-go, state-dependent baseline, and Fisher Information Matrix |
