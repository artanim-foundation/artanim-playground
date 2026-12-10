# Method Progression & Ablation Study

This document tracks the evolution of all training methods (DeepMimic, AMP, ADD, Joystick) through our research. Each section shows what changed, why, and the measured impact. Data comes from `explainability.py` analysis and `eval_cpu_metrics.json` across 200+ experiments.

**Legend:** imPos = joint position imitation fidelity `exp(-0.25*MSE)`. MPJPE = mean per-joint position error (mm). Score = joystick tracking accuracy `(lin * ang)`. Skating = foot sliding ratio (lower = better). NPSS = normalized power spectrum similarity (lower = better spectral match). Jitter = motion smoothness (lower = smoother).

---

## 1. DeepMimic Imitation (Non-Joystick)

Pure motion imitation — no velocity commands. The policy's only goal is to reproduce the reference walk cycle.

### Progression

| Config | MM imPos | LL imPos | Key Change | Date |
|--------|----------|----------|------------|------|
| Baseline (cinert obs) | 0.908 (Unity) | — | Initial implementation | 2026-03 |
| cinert-free (251→191 obs) | — | 0.905 (Unity) | Removed cinert, closed CPU-Unity gap for LL | 2026-03-19 |
| **P6 stiffness fix** | **0.957 (Unity)** | 0.905 | MJCF stiffness capped at 0.1×kp, 14 joints. No algo change. | 2026-04-21 |

**Insight:** +4.8% imPos from physics tuning alone. No algorithmic change was needed — the MJCF actuator stiffness was too high, fighting the reference motion. `mjcf_tools/mjcf_identification.py --fix-stiffness` is now integrated into `mjcf_tools/fbx2mj_mink.py` (runs automatically).

### P6 DM-MM per-motion (all 100% survival, Unity-validated)

| Motion | imPos | MPJPE (mm) |
|--------|-------|------------|
| Happy | 0.971 | 35 |
| Neutral | 0.965 | 38 |
| Relaxed | 0.963 | 30 |
| Sad | 0.962 | 25 |
| Drag | 0.961 | 41 |
| Wounded | 0.961 | 30 |
| Fashion | 0.947 | 47 |
| Angry | 0.922 | 60 |
| **AVG** | **0.957** | **38** |

---

## 2. AMP (Adversarial Motion Priors)

Style-based reward from a discriminator trained to distinguish agent from reference motion.

### Progression

| Config | MM imPos | LL imPos | Key Change | Date |
|--------|----------|----------|------------|------|
| exp11 (first working) | 0.720 | — | gradient_penalty=10, ReLU | 2026-03 |
| exp13 (conservative) | 0.756 (CPU) | — | gradient_penalty=5, SiLU, dropout=0.3 | 2026-04-02 |
| Hybrid (task=0.05) | — | 0.742 (CPU) | Hybrid reward prevents disc saturation | 2026-04-02 |
| P6 MJCF | 0.819 (50M) | — | Stiffness fix, same as DM P6 | 2026-04-20 |
| Release configs (CPU) | 0.756 | 0.734 | `release_amp_mm.yaml`, `release_amp_ll_smooth.yaml` | 2026-04-03 |
| **Unity validation** | **0.661** | **0.675** | Fashion/Angry crash in Unity (31-61% surv) | 2026-04-23 |

**Insight:** AMP is fundamentally limited by discriminator ceiling — once the disc can't distinguish agent from ref (typically by 50M steps), style reward gradient vanishes. Dropout 0.3 is the best pure-style regularizer. Per-motion overrides needed for hard motions (Fashion hybrid 0.3/0.7, Wounded hybrid 0.5/0.5 on MM). Unity deployment reveals much larger gaps than CPU eval: Fashion and Angry crash in deployment despite 100% CPU survival, dropping the 8-motion Unity avg to 0.661 (MM) and 0.675 (LL).

### AMP Failure Modes (documented in `docs/amp_failure_analysis.md`)

1. **Disc saturation**: Accuracy reaches ~100%, style reward gradient → 0
2. **Fashion loop seam**: MM Fashion has a sharp motion discontinuity at loop boundary. Disc exploits this as easy negative signal.
3. **Temporal aliasing**: Wounded/Sad have similar adjacent frames — disc can't distinguish them, reward noise increases.

---

## 3. ADD (Adversarial Differential Discriminator)

Displacement-based discriminator: `[ref(t) - agent(t), ref(t+1) - agent(t+1)]`. Positive sample is the zero vector (perfect tracking). Based on Zhang et al., SIGGRAPH Asia 2025.

### Progression

| Config | MM imPos | LL imPos | Key Change | Date |
|--------|----------|----------|------------|------|
| v1 hyb0.05 | 0.878 (Fashion) | 0.842 (Wounded) | First ADD implementation | 2026-04-09 |
| **v2 hyb15 (MM winner)** | **0.880** | — | task=0.15 fixes disc saturation | 2026-04-10 |
| **v2 robust-h10 (LL winner)** | — | **0.880** | robust reward + task=0.10 | 2026-04-10 |

**Insight:** ADD disc saturates even faster than AMP (zero vector trivially separable by 22M steps). Hybrid task reward is mandatory. ADD beats AMP by +12-14% because displacement provides a stronger learning signal than raw observation comparison. Both converge to equivalent 0.880 avg imPos.

### ADD vs AMP vs DM — Summary

| Method | MM CPU | MM Unity | LL CPU | LL Unity | Advantage | Limitation |
|--------|--------|----------|--------|----------|-----------|------------|
| **DM P6** | **0.957** | **0.957** | 0.905 | 0.905 | Highest fidelity, simplest | No style generalization |
| ADD v2 | 0.880 | 0.875 | 0.880 | 0.877 | Best adversarial, 100% surv | Disc saturates, needs hybrid |
| AMP | 0.756 | 0.661 | 0.734 | 0.675 | True style transfer | Fashion/Angry crash in Unity |

---

## 4. Joystick (Velocity Command Control)

The character must follow velocity commands (forward, lateral, angular) while maintaining the reference walk style. This is the production task — joystick control is what ships to Unity.

### Full Progression (chronological)

| # | Config | MM imPos | MM Score | MM Ang | Survival | Key Change | Date |
|---|--------|----------|----------|--------|----------|------------|------|
| 1 | DM Baseline | 0.788 | 0.837 | 0.682 | 100% | First joystick implementation | 2026-03-19 |
| 2 | Jerk sweep (best J10) | 0.806 | 0.843 | 0.700 | 100% | Smoothness jerk penalty -0.10 | 2026-04-15 |
| 3 | **v2 BeyondMimic** | 0.790 | 0.884 | 0.839 | 100% | anchor_relative + phase_speed + exclude_root_vel + jerk | 2026-04-16 |
| 4 | Path Frame (Olaf) | 0.790 | 0.894 | 0.833 | 100% | Frame-integrated commands, no tracking reward | 2026-04-17 |
| 5 | Architecture search | 0.888 | 0.893 | — | 100% | net-256×4 — +2% imPos but worse direction | 2026-04-18 |
| 6 | P6 MJCF | 0.829 | ~0.88 | — | 87.5% | Stiffness fix (Wounded 48% crash) | 2026-04-21 |
| 7 | D4 (smooth+bidir) | 0.837 | 0.901 | 0.866 | 100% | cmd_smoothing=0.5 + bidir_phase | 2026-04-21 |
| 8 | **D4fix (production)** | **0.854** | **0.901** | **0.871** | **100%** | Bidir frame fix (cmd[0] direct) | 2026-04-22 |

### D4fix vs P6 Baseline — Explainability Comparison (MM)

| Motion | P6 MPJPE | D4fix MPJPE | Δ | P6 Score | D4fix Score | P6 Jitter | D4fix Jitter |
|--------|----------|-------------|---|----------|-------------|-----------|--------------|
| Neutral | 101 | 162 | +61 | 0.894 | 0.904 | 60 | 89 |
| Angry | 214 | 227 | +13 | 0.912 | 0.884 | 81 | 117 |
| Drag | 145 | 160 | +15 | 0.914 | 0.902 | 68 | 90 |
| Fashion | 178 | 196 | +17 | 0.898 | 0.904 | 67 | 105 |
| Happy | 155 | 171 | +16 | 0.898 | 0.909 | 72 | 87 |
| Relaxed | 96 | 165 | +69 | 0.915 | 0.902 | 36 | 110 |
| Sad | 94 | 133 | +39 | 0.913 | 0.902 | 36 | 123 |
| Wounded | **495** | **94** | **-401** | 0.718 | 0.905 | 130 | 72 |
| **AVG** | **185** | **163** | **-21** | **0.883** | **0.901** | | |

**Key tradeoff:** D4fix increases jitter (+50% avg) because command smoothing delays phase transitions, but dramatically improves Wounded (495→94mm MPJPE, 48%→100% survival) and improves overall tracking (+2% score). The NPSS improvement shows the gait rhythm is more natural despite higher per-frame jitter.

### D4fix MM — Unity Validation (16/16 PASSED, 2026-04-23)

| Motion | Surv | imPos | CPU Score | Unity Score | Δ |
|--------|------|-------|-----------|-------------|---|
| Neutral | 100% | 0.873 | 0.904 | 0.915 | +0.012 |
| Angry | 100% | 0.730 | 0.884 | 0.917 | +0.033 |
| Drag | 100% | 0.870 | 0.902 | 0.913 | +0.010 |
| Fashion | 100% | 0.818 | 0.904 | 0.915 | +0.012 |
| Happy | 100% | 0.846 | 0.909 | 0.916 | +0.007 |
| Relaxed | 100% | 0.913 | 0.902 | 0.918 | +0.016 |
| Sad | 100% | 0.920 | 0.902 | 0.918 | +0.016 |
| Wounded | 100% | 0.861 | 0.905 | 0.914 | +0.008 |
| **AVG** | **100%** | **0.854** | **0.901** | **0.916** | **+0.014** |

### D4fix LL — Unity Validation (8/8 PASSED)

| Motion | Surv | imPos | CPU Score | Unity Score | MPJPE | Bottleneck |
|--------|------|-------|-----------|-------------|-------|------------|
| Neutral | 100% | 0.792 | 0.884 | 0.917 | 101 | Balanced |
| Angry | 100% | 0.745 | 0.902 | 0.917 | 175 | Upper body |
| Drag | 100% | 0.877 | 0.910 | 0.917 | 94 | Lower body |
| Fashion | 100% | 0.792 | 0.879 | 0.916 | 149 | Upper body |
| Happy | 100% | 0.732 | 0.875 | 0.914 | 221 | Upper body |
| Relaxed | 100% | 0.807 | 0.863 | 0.917 | 123 | Balanced |
| Sad | 100% | 0.868 | 0.896 | 0.918 | 98 | Balanced |
| Wounded | 100% | 0.863 | 0.889 | 0.917 | 162 | Upper body |
| **AVG** | **100%** | **0.809** | **0.887** | **0.917** | **140** | |

LL Fashion: from 21% survival / 0.302 imPos (buggy bidir) → **100% / 0.792** (fixed). The frame mismatch made phase depend only on lateral commands — LL Fashion's crossing-step catwalk couldn't tolerate random phase freezing during crossover steps.

---

## 5. Approaches That Failed

### 5a. ADD + Joystick

| Metric | DM Joystick | ADD Joystick |
|--------|-------------|--------------|
| Avg survival | **100%** | 72% |
| Tracking lin | 0.949 | 0.946 |
| Tracking ang | 0.803 | 0.802 |
| Crashes | 0/8 | 2/8 (Happy 12%, Wounded 18%) |

Discriminator hurts joystick stability without improving tracking. DM reward alone is better for command following.

### 5b. Curriculum (DOE D7, D7v2)

Restricting early training to forward-only commands prevents learning stop/turn stability. Both absolute range curriculum and relative range curriculum fail — 4-5/8 motions crash at 15-40% survival. The problem is that a character that only learned forward motion in early training never develops the balance needed for lateral/rotational commands.

### 5c. Action EMA Smoothing

Even mild EMA (alpha=0.5) reduces survival to 30%. Compounding filter lag breaks policy learning — the agent can't make fast corrections needed for balance recovery.

### 5d. VMP/AMOR Reward Formulations

Raw -L2 reward fails (0% survival). LINEAR `max(0, 1-k*err^2)` works but -19% vs DM `exp(-k*MSE)`. AMOR Dirichlet weighting adds noise, hurts fidelity. The exponential reward formulation is optimal for single-motion imitation.

### 5e. Path Frame (Olaf-style)

Architecturally promising (no explicit tracking reward needed) but walks at 34-37% of commanded speed. Fundamental limitation of frame-integrated velocity control — can't be fixed without reintroducing the reward competition it was designed to avoid.

### 5f. Network Architecture Search

256×4 network improves imPos +2% but worsens direction tracking. 512-256-128 pyramid hurts. The joystick-imitation tradeoff is a reward landscape problem, not an architecture bottleneck.

---

## 6. Key Ablation Findings

### What matters most (ranked by impact)

| Rank | Intervention | Impact | Type |
|------|-------------|--------|------|
| 1 | MJCF P6 stiffness fix | +4.8% DM imPos (0.908→0.957) | Physics |
| 2 | ADD hybrid reward | +12-14% vs AMP (0.756→0.880) | Algorithm |
| 3 | Command smoothing + bidir phase | Wounded 48%→100% survival | Joystick |
| 4 | BeyondMimic anchor-relative | +23% angular tracking | Joystick |
| 5 | cinert removal (obs 251→191) | Closed CPU-Unity gap for LL | Deployment |
| 6 | Phase-speed coupling | Enables speed-proportional gait | Joystick |
| 7 | Bidir frame fix | LL Fashion 21%→100% survival | Bugfix |
| 8 | Disc dropout 0.3 | Best AMP pure-style regularizer | Training |

### Production Configs (final, 2026-04-23)

| Task | Config | Flags |
|------|--------|-------|
| DM Imitation (MM) | `release_amp_mm.yaml` → P6 MJCF | Standard PPO, P6 stiffness fix |
| DM Imitation (LL) | `release_amp_ll_smooth.yaml` → P6 MJCF | cinert-free obs |
| AMP Style (MM) | `release_amp_mm.yaml` | dropout=0.3, disc-only |
| AMP Style (LL) | `release_amp_ll_smooth.yaml` | smooth + task=0.05 hybrid |
| ADD (MM) | `release_add_mm.yaml` | hyb15, task=0.15 |
| ADD (LL) | `release_add_ll.yaml` | robust + task=0.10 |
| **Joystick (MM/LL)** | D4fix | `--cmd_smoothing=0.5 --bidir_phase` + v2 baseline |

### D4fix Joystick Production Flags
```
--anchor_relative --phase_speed --exclude_root_vel --smoothness_jerk=-0.01
--cmd_smoothing=0.5 --bidir_phase
```

---

## 7. Cross-Method Comparison (all on 8-motion avg)

| Method | MM CPU imPos | LL CPU imPos | MM Unity | LL Unity | Notes |
|--------|-------------|-------------|----------|----------|-------|
| **DM P6** | 0.957 | 0.905 | 0.957 | 0.905 | Best fidelity, pure imitation |
| ADD v2 | 0.880 | 0.880 | **0.875** | **0.877** | Best adversarial, <1% CPU-Unity gap |
| AMP | 0.756 | 0.734 | **0.661** | **0.675** | Disc-limited, Fashion/Angry crash in Unity |
| **D4fix Joystick** (MM) | 0.854 | — | 0.854 | — | Best joystick MM |
| **D4fix Joystick** (LL) | — | 0.809 | — | 0.809 | Best joystick LL |

The ~10-15% gap between DM imitation (0.957) and D4fix joystick (0.854) is the cost of adding velocity command control. This gap is consistent across all methods and architectures — it's a fundamental reward competition between "imitate the reference" and "follow the commanded velocity."
