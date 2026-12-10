# SOTA Physics-Based Motion Imitation Survey (2024-2025)

Survey of methods relevant to our paper "Animation fidelity in physics-based humanoid controllers".
Conducted 2026-04-09. Focus: single-motion imitation fidelity, adversarial vs explicit rewards, Unity deployment.

---

## Methods We Implement

### DeepMimic (Peng et al., SIGGRAPH 2018)
- **Approach**: Explicit tracking rewards (exp(-k * MSE) per component: joint pos, vel, COM, end-effector)
- **Strengths**: High fidelity on single motions, stable training, interpretable rewards
- **Weaknesses**: One policy per motion, reward engineering required
- **Our implementation**: JAX/MJX PPO, deployed in Unity via ONNX

### AMP — Adversarial Motion Priors (Peng et al., SIGGRAPH 2021)
- **Approach**: GAN-style discriminator on (s, s') state transitions replaces hand-crafted rewards
- **Strengths**: No reward engineering, captures motion style, scales to multiple motions
- **Weaknesses**: Mode collapse on hard motions, training instability, lower single-motion fidelity than DeepMimic
- **Our implementation**: JAX/MJX with MimicKit extensions (replay buffer, regularization), deployed in Unity

### ADD — Adversarial Differential Discriminator (Zhang et al., SIGGRAPH Asia 2025)
- **Paper**: arxiv 2505.04961
- **Approach**: Discriminator receives displacement vectors (ref - agent) instead of absolute transitions. Positive sample = zero vector (perfect tracking). Gradient penalty on agent (negative) samples.
- **Key insight**: Displacement-based signal is tighter than absolute transitions — the only "expert" behavior is perfect tracking
- **Our implementation**: Complete in JAX/MJX with disc_dropout=0.3, hybrid reward for hard motions, loop smoothing.

#### Our findings (8-motion evaluation, 100M steps each)
- **Avg imPos: 0.543** vs AMP 0.742 (-27%) vs DeepMimic 0.909 (-40%)
- 6/8 motions 100% CPU survival, 2/8 require hybrid reward (Fashion 23%, Drag 16% with pure style)
- Paper hyperparams (GP=1, disc_lr=5e-4) both harmful: v2 full paper = 0% survival; disc_lr=5e-4 alone = 56% survival, imPos 0.283. Our best: GP=5, disc_lr=1e-4.
- **Root cause — discriminator saturation**: zero-vector positive sample makes classification trivially easy. Disc reaches 100% accuracy by step 22M and stays saturated (BCE loss 0.0002 vs AMP's 0.70). Agent displacement norm stays ~21 across 100M steps — no useful gradient flows back.
- This is fundamental to ADD's formulation, not a tuning issue. AMP works better because expert state transitions are diverse and overlap with agent transitions, keeping the adversarial game alive.

---

## Disney Research Pipeline (Serifi, Grandia, Knoop, Baecher et al.)

All from the same Disney Research group. Consistent methodology: DeepMimic-style explicit rewards, Isaac Gym, PD control with Coulomb friction, domain randomization for sim-to-real.

### VMP — Versatile Motion Priors (Serifi et al., SIGGRAPH Asia 2024)
- **Paper**: Part of "Lifelike Motions for Robotic Characters" PhD thesis (Serifi, ETH 2025)
- **Approach**: 2-stage pipeline: (1) beta-VAE on motion windows (61 frames, d_z=64) learns kinematic latent space, (2) PPO policy conditioned on (target_frame + latent_code) with explicit tracking rewards
- **Key innovation**: Per-frame latent codes (not per-clip like CALM/ASE) enable instant reactivity. No adversarial training — avoids mode collapse entirely.
- **Results**: Joint MAE 4.15 deg (vs CALM's 7.83 deg). LDA motion discrimination 0.854 (vs CALM 0.687). Training: 10h VAE + 48h RL on RTX 4090.
- **Motion data**: 11 hours (CMU + Reallusion + Mixamo), unfiltered
- **Sim-to-real**: Demonstrated on LIME bipedal robot (20 DOF)
- **Relevance to us**: VAE overkill for single-motion, but validates explicit rewards > adversarial for fidelity. Reward formulation directly comparable to ours. Smoothness reward (action rate + action acceleration + torque) more complete than ours.
- **Transferable ideas**: Second-order action penalty (jerk), higher alive bonus (6.0), 2-action history in obs

### AMOR — Adaptive Character Control through Multi-Objective RL (Alegre, Serifi et al., SIGGRAPH 2025)
- **Paper**: arxiv 2505.23708
- **Approach**: Multi-Objective PPO (MOPPO) — policy conditioned on reward weight vector w, spans Pareto front. 7 objectives: upper body, lower body, feet, end-effectors, root orientation, velocity, smoothness. Post-training weight tuning without retraining.
- **Hierarchical extension**: High-Level Policy selects weights dynamically using discriminator-based implicit reward
- **Results**: HLP improves joint MAE by 4.7% over uniform weights. Enables per-motion, per-timestep weight adaptation.
- **Relevance to us**: Interesting concept but overkill for single-motion. The 7-way reward decomposition is a good reference for reward engineering.

### BDX Droid — Design and Control of a Bipedal Robotic Character (Grandia et al., RSS 2024)
- **Paper**: arxiv 2501.05204
- **Approach**: DeepMimic-style imitation for Disney BDX droid (14 DOF, 0.66m). 3-layer animation engine for runtime composition (background + triggered + joystick). Separate policies for standing/walking/episodic motions.
- **Results**: Joint MAE 0.027-0.123 rad. ~10h public deployment, zero falls.
- **Relevance to us**: Validates pure imitation rewards (no AMP). Contact matching reward, aggressive joint tracking weights (15-100x) worth noting.

### Olaf (Muller et al., 2025) — arxiv 2512.16705
- DeepMimic rewards + thermal CBFs + impact noise reduction for Olaf robot
- Not relevant to virtual character animation

### Robot Crash Course (Strauch et al., 2025) — arxiv 2511.10635
- Safe robot falling, not motion imitation. Same team.

---

## Highly Relevant SOTA (Single-Motion Fidelity)

### MimicKit (Peng, 2025) — arxiv 2510.13794
- **Unified framework** implementing DeepMimic, AMP, ADD in single codebase
- Canonical reference for fair method comparison under identical conditions
- Our AMP implementation already uses MimicKit extensions (replay buffer, regularization)

### ReGAIL — Toward Agile Character Control from a Single Reference Motion (Boursin et al., MIG 2024)
- Modifies GAIL for single-motion: relative features in discriminator, servo gains as part of action space
- Directly comparable to our DeepMimic/AMP single-motion setup
- HAL: hal-04807545

### Feature-Based vs. GAN-Based Learning from Demonstrations (Li et al., 2025) — arxiv 2507.05906
- **Survey** analyzing explicit tracking (DeepMimic) vs adversarial (AMP) approaches
- Concludes: feature-based excels at fidelity, GAN-based offers scalability but suffers training instability
- Directly supports our paper's fidelity comparison thesis

### BeyondMimic (Liao et al., 2025) — arxiv 2508.08241
- Compact motion tracking with unified hyperparameters across dynamic behaviors
- Extends via classifier-guided diffusion for downstream tasks
- Claims SOTA tracking quality

---

## Context Papers (Scale, Deployment, Methodology)

### PHC — Perpetual Humanoid Control (Luo et al., ICLR 2023)
- Progressive training + residual force for failure recovery
- SMPL humanoid, IsaacGym, AMASS dataset
- Targets robustness, not fidelity. Not directly comparable for our paper.

### PULSE — Universal Humanoid Motion Representations (Luo et al., ICLR 2024) — arxiv 2310.04582
- 32-dim universal motion latent from AMASS with 99.8% coverage
- Builds on PHC's progressive multiplicative control

### ProtoMotions (2024)
- 8-frame discriminator history, SMPL-X, large-scale pre-training
- We tested their multi-frame disc approach — overfits on single-motion loops

### Meta Motivo
- Unsupervised reward-conditioned policy (td-mpc2), dm_control humanoid
- Different paradigm — not applicable to single-motion fidelity

### SONIC — Supersizing Motion Tracking (NVIDIA, 2025) — arxiv 2511.07820
- Scales tracking to 100M+ frames (700h), 42M params, 9k GPU hours
- 100% success on 50 diverse motions on Unitree G1
- Shows scaling data/compute/model all help

### CLoSD — Closing the Loop between Simulation and Diffusion (ICLR 2025) — arxiv 2410.03441
- Diffusion planner + physics tracker in closed loop
- Tracking component is relevant as a motion imitator

### ASAP — Aligning Simulation and Real-World Physics (RSS 2025) — arxiv 2502.01143
- Sim-to-real via delta action model from real-world data
- Relevant for our sim-to-sim (MJX-to-Unity) transfer methodology

### SuperPADL — Scaling Language-Directed Control (SIGGRAPH 2024) — arxiv 2407.10481
- Scales text-to-motion to 5000+ skills via progressive distillation
- Single-motion experts as base stage

### AMP+SAC (Lessa et al., NeurIPS 2025) — arxiv 2509.24539
- SAC instead of PPO for AMP, better replay efficiency
- Tested on quadruped (Unitree Go2), not humanoid

### MuJoCo Playground (Zakka et al., RSS 2025) — arxiv 2502.08844
- Our platform paper. GPU-accelerated robot learning on MJX.

### ExBody2 (Ji et al., 2024) — arxiv 2412.13196
- Expressive humanoid whole-body control, teacher-student distillation

### InterMimic (Xu et al., CVPR 2025) — arxiv 2502.20390
- Physics-based human-object interaction, curriculum + distillation

### VideoMimic (Allshire et al., CoRL 2025) — arxiv 2505.03729
- Video-to-policy pipeline, real-to-sim-to-real

---

## Key Insights for Our Paper

### 1. Fidelity vs Scalability Tradeoff
- **Feature-based (DeepMimic)**: Best single-motion fidelity, interpretable, stable
- **GAN-based (AMP)**: Scalable, captures style, but lower fidelity and training instability
- **ADD**: Theoretically tighter signal via displacement, but harder to train
- **VMP**: Explicit rewards + VAE = best of both (fidelity + multi-motion)
- Our paper demonstrates this tradeoff empirically with production deployment

### 2. No One Uses Adversarial Training for High Fidelity
- VMP (SIGGRAPH Asia 2024): explicitly avoids AMP, uses explicit rewards
- BDX/Olaf/AMOR (Disney Research): all use DeepMimic-style rewards
- Feature-Based vs GAN-Based survey confirms: explicit > adversarial for fidelity
- AMP/ADD strengths are scalability and reward-free training, not fidelity

### 3. Production Deployment Gap
- No SOTA paper deploys in Unity3D for production
- Most use IsaacGym for training + real robot or IsaacGym viewer for evaluation
- Our MJX → Unity pipeline is novel in providing production-ready deployment
- The sim-to-sim transfer gap (MJX training → Unity deployment) is a real contribution

### 4. Metrics Landscape
- Most papers report: joint MAE (deg/rad), end-effector MAE (m), success rate
- Few papers use cross-correlation, NPSS, or jitter metrics
- Our multi-metric evaluation (rotation fidelity, EE distance, velocity cross-correlation) is more comprehensive
- VMP ablation format (Table 2) is a good model for our results presentation
