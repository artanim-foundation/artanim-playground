# AMP Discriminator Failure Analysis: Fashion & Wounded

## Summary

AMP-MM pure-style training (task=0, style=1) achieves 100% CPU survival on 6/8 walk styles but fails on Fashion (22%) and Wounded (11%). Root cause analysis reveals two distinct failure modes stemming from reference motion properties interacting with the discriminator's limited temporal context.

## Discriminator Architecture

The AMP discriminator receives exactly **2 consecutive frames** `[obs(t), obs(t+1)]` through a feedforward MLP (1024→1024→512→1). Features per frame: joint positions, joint velocities, root velocity, root angular velocity, end-effector positions — all in root-local frame. Fixed frame spacing at ctrl_dt=0.024s. No temporal history, no attention, no frame-rate jitter.

Reference transitions are sampled uniformly from precomputed consecutive pairs. The loop wrap (last→first frame) is **not included** — the clip is linear, not cyclic.

## Failure Mode 1: Temporal Aliasing (Wounded)

**92.8% of all frame pairs** in Wounded have cosine similarity > 0.95 (vs 27.6% for Neutral). Mean pairwise similarity is 0.973. Three joints are completely frozen. The motion is a subtle limp with tiny variations around a near-constant pose.

**Consequence**: The discriminator cannot learn a meaningful decision boundary when nearly all expert samples look identical. It collapses to outputting a near-constant reward for any input, providing no learning signal.

| Motion   | Frac>0.95 | MeanSim | ROM(rad) | Static Joints |
|----------|-----------|---------|----------|---------------|
| Wounded  | 0.928     | 0.973   | 9.8      | 3 (frozen)    |
| Neutral  | 0.276     | 0.895   | 11.6     | 5             |
| Angry    | 0.195     | 0.806   | 18.6     | 2             |

## Failure Mode 2: Loop Seam Discontinuity (Fashion)

Fashion has the worst velocity discontinuity at the loop boundary: **5.2× the mean per-frame velocity change**. The worst joint (`RightFoot_z`) shows a 293 rad/s² acceleration spike at the seam. Otherwise Fashion has good motion diversity (ROM=16.6, only 13.3% aliased frames).

**Consequence**: The discriminator must accommodate physically impossible velocity spikes as "expert" data. This poisons the learned reward boundary — the discriminator becomes permissive of unnatural jerky transitions, allowing the policy to learn unstable gaits.

| Motion   | PosLoop | VelLoop | ROM(rad) |
|----------|---------|---------|----------|
| Fashion  | 2.9×    | **5.2×** | 16.6    |
| Neutral  | 1.8×    | 1.6×    | 11.6    |
| Happy    | 3.0×    | 3.3×    | 14.2    |

## Difficulty Rankings

Composite difficulty score combining aliasing risk, loop quality, and motion diversity:

| Motion   | Score | Primary Risk     | CPU Surv (pure) | CPU Surv (hybrid) |
|----------|-------|-----------------|-----------------|-------------------|
| Sad      | 0.811 | loop + static   | 100%            | —                 |
| Wounded  | 0.707 | temporal aliasing| 11%             | **100%**          |
| Relaxed  | 0.677 | loop + static   | 100%            | —                 |
| Fashion  | 0.400 | loop seam       | 22%             | 30.5%             |
| Angry    | 0.304 | low risk        | 100%            | —                 |

Sad (0.811) is predicted as the next most likely failure if conditions change (e.g., longer episodes, different seed).

## MJX → CPU Transfer Gap

An additional observation: Fashion has 88.7% MJX survival but only 22% CPU survival, indicating a significant MJX→CPU transfer gap beyond the discriminator issue. The sim-to-sim gap amplifies the discriminator's marginal learning.

| Variant         | MJX Surv | CPU Surv |
|-----------------|----------|----------|
| Fashion pure    | 88.7%    | 22.1%    |
| Fashion hybrid  | 91.8%    | 30.5%    |
| Wounded pure    | 0.0%     | 11.1%    |
| Wounded hybrid  | 72.4%    | 100.0%   |

## Validated Fixes (April 2026)

All 8 AMP-MM motions and all 8 AMP-LL motions now achieve **100% Unity survival** using a combination of techniques.

### Fix 1: Discriminator Dropout (Neutral improvement, general regularizer)

**Parameter**: `amp.disc_dropout_rate=0.3` (default in `release_amp_mm.yaml`).

Dropout on the discriminator hidden layers prevents it from memorizing the reference distribution. This acts as a general-purpose regularizer that improves imitation quality on well-behaved motions without hurting convergence.

| Config | Unity imPos | Unity Survival | Delta |
|--------|-------------|----------------|-------|
| Baseline (no dropout) | 0.775 | 100% | — |
| **disc_dropout=0.3** | **0.815** | **100%** | **+5.2%** |
| disc_dropout=0.1 | 0.801 | 100% | +3.2% |

Experiment: `logs/20260402-233243-sweep-dropout03-Neutral`.

### Fix 2: Hybrid Reward (Fashion, Wounded, Angry on MM)

**Parameters**: `amp.task_reward_weight=0.3 amp.style_reward_weight=0.7` (Fashion/Angry) or `0.5/0.5` (Wounded).

Adding DeepMimic task reward provides a stable imitation tracking signal that doesn't depend on discriminator quality. The small task component bootstraps survival while style reward dominates motion quality.

| Motion | Pure Style Surv | Hybrid Config | Hybrid Unity imPos | Hybrid Unity Surv |
|--------|----------------|---------------|--------------------|--------------------|
| Fashion | 22% CPU | task=0.3, style=0.7 | **0.740** | **100%** |
| Wounded | 11% CPU | task=0.5, style=0.5 | 0.693 | 100% |
| Angry | 61% Unity | task=0.3, style=0.7 | 0.570 | 100% |

Experiments: `logs/20260403-011213-hybrid03-Fashion`, `logs/20260331-001616-release-AMP-MM-hybrid`.

### Fix 3: Loop Seam Smoothing + Reference Noise (Fashion on LL)

**Parameters**: Smooth motion CSV + `amp.ref_noise_std=0.02`.

Loop seam smoothing (`validation/smooth_loop_seam.py`) cosine-blends the last N frames toward the first, removing velocity discontinuities. Reference noise injection adds small Gaussian noise to expert transitions, preventing the discriminator from overfitting on the smoothed seam boundary.

| Motion | Before | After (smooth + noise) |
|--------|--------|------------------------|
| Fashion LL Unity Surv | 38% | **100%** |
| Fashion LL Unity imPos | 0.323 | **0.751** |

Fashion results with 10 blend frames:
| Metric | Before | After |
|--------|--------|-------|
| pos_ratio | 2.86× | 0.06× |
| vel_ratio | 4.96× | 1.31× |
| worst joint (Neck_y) | 51.2× | 1.0× |

Experiment: `logs/-fashionLL-smooth-rn002-s42`.

### Fix Summary: Per-Motion Recipe

| Motion | MM Config | LL Config |
|--------|-----------|-----------|
| Neutral | disc_dropout=0.3 | smooth + task=0.05 |
| Angry | hybrid 0.3/0.7 | smooth + task=0.05 |
| Drag | disc_dropout=0.3 | smooth + task=0.05 |
| Fashion | **hybrid 0.3/0.7** | **smooth + ref_noise=0.02** |
| Happy | disc_dropout=0.3 | smooth + task=0.05 |
| Relaxed | disc_dropout=0.3 | smooth + task=0.05 |
| Sad | disc_dropout=0.3 | smooth + task=0.05 |
| Wounded | **hybrid 0.5/0.5** | smooth + task=0.05 |

### Research That Did NOT Work

- **Multi-frame discriminator** (hist4, hist8, dilated): Adversarial overfitting — fast improvement at 50M but collapse by 100M. 2-frame disc remains best.
- **Small discriminator** ([512, 256]): Insufficient capacity to learn useful reward signal.
- **Close dilated offsets** ([3]): Makes disc stronger, accelerates overfitting.
- **Policy dropout** (0.1): Kills training (15% survival at 50M).
- **DM PPO hyperparams on AMP** (exp18): 2× PPO config hurts AMP imPos by ~40%.

## Explanatory Method

To diagnose AMP discriminator failures:

1. **Motion difficulty scoring** — compute temporal aliasing (Frac>0.95 cosine similarity), loop seam quality (pos/vel ratio), and ROM diversity. These predict discriminator failure before training.

2. **Discriminator reward visualization** — plot D(s,s') over CPU rollout time, overlaid with root height and reference phase. Flat D = discriminator blindness (Wounded), spiky D = loop seam artifacts (Fashion).

3. **Three-motion canary set** — Neutral (easy), Fashion (loop seam), Wounded (aliasing). Quick 20M-step experiments test if a fix addresses each failure mode without regressing the easy case.

4. **Disc power sweep** — Systematic evaluation of regularization techniques (dropout, dilated offsets, capacity) on Neutral, then promote winners to hard motions.
