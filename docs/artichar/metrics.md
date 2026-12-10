# Evaluation metrics

Two metric sets check a trained policy:

- **Pipeline metrics** (`validation/metrics.py`) compare the same policy on
  MJX (training), MuJoCo C on the CPU, and Unity. They check that the
  deployment does not change the behaviour.
- **Fidelity metrics** (`validation/evaluate_animation_fidelity_unity.py`,
  `validation/motionlife.py`) score how close the motion looks to the
  reference, from world-space body trajectories.

## Data flow

```
training (MJX)             CPU (eval_policy.py)        Unity headless test
reference_metrics.json     eval_cpu_metrics.json       test_qpos_*.json
          \                        |                        /
           +------ deepmimic/compare_ref.py (MuJoCo FK) ---+
                                   |
       {motion}_REF.csv, _CPU.csv, _UNITY.csv, fidelity_metrics.json
```

All three rollouts start from the first reference frame with the root x, y
set to zero, so their numbers are directly comparable.

## Pipeline metrics

DeepMimic tracking terms, each in [0, 1] (1 is perfect):

| Metric | Formula | Measures |
|---|---|---|
| `imitation_pos` | `exp(-0.25 Σ (q[7:] - q_ref[7:])²)` | joint angles (root excluded) |
| `imitation_vel` | `exp(-0.01 Σ (v - v_ref)²)` | joint velocities |
| `imitation_com` | `exp(-5 Σ (q[:2] - q_ref[:2])²)` | root XY position |
| `imitation_com_vel` | `exp(-1 Σ (v[:3] - v_ref[:3])²)` | root velocity |
| `imitation_endeffector` | `exp(-40 e_pos) · exp(-10 e_rot)` | 6 end-effector poses |

Stability: `survival_rate` (fraction of upright frames), `avg_height`,
`distance`. Secondary terms (warn only): orientation, vertical and roll/pitch
velocity, hip and knee deviation, joint limits, pose, alive.

Pass/fail in the three-way report: primary terms must lie within 2σ of the
MJX mean, stability within 3σ (survival fails below the reference minus
0.1), secondary terms only warn. Without a σ, the tolerance is 15 %.

Unity records only `qpos`. `qvel` is rebuilt with `mj_differentiate`
(quaternion aware) or a finite difference. The report keeps the one closer
to the CPU values.

`validation/explainability.py` adds MPJPE (upper and lower body), velocity
and acceleration errors, gait frequency and phase, foot skating, and a
failure taxonomy (share of frames with good, mild, moderate or large error).

## Fidelity metrics

| Metric | Measures | Better |
|---|---|---|
| RotDist | mean rotation distance over all joints (rad) | lower |
| PosDist | mean root-relative end-effector distance (m) | lower |
| NPSS | power-spectrum similarity (FFT + earth mover's distance) | lower |
| Jitter | L1 norm of the angular acceleration change | lower |
| EE Diff | mean hand and foot distance difference (cm) | lower |
| AFI | Animation Fidelity Index, mean of 5 components | higher |
| MotionLife | phase-tolerant score, 8 sub-scores | higher |

### Animation Fidelity Index (AFI5)

`afi = mean(afi_vel_root, afi_vel_joints, afi_ee_vel, afi_microvel, afi_chain_lag)`.
Each component lies in [0, 1], and the plain mean gives each one a fifth of
the score.

| Component | Signal | Dim |
|---|---|---|
| `afi_vel_root` | root linear speed `‖d/dt root‖` | 1 |
| `afi_vel_joints` | per-body angular speed `‖ω‖` | 22 |
| `afi_ee_vel` | root-relative hand and foot speed `‖d/dt (ee − root)‖` | 4 |
| `afi_microvel` | high-frequency envelope `‖HPF₃Hz(‖ω‖)‖` (Butterworth, order 4, zero phase) | 22 |
| `afi_chain_lag` | `exp(−2 · mean‖τ_ref − τ_res‖ / τ_max)` over 21 parent→child edges | 21 |

The first four are cosine similarities of non-negative magnitudes over time.
For `afi_chain_lag`, `τ` is the signed cross-correlation lag of the child
speed against the parent speed (`τ_max` = 0.25 s). It scores proximal-to-distal
follow-through ("overlapping action"). The score uses the signed lag error,
so a chain that propagates in the wrong direction does not score well.

The 22 bodies follow Unity's `HumanBodyBones` humanoid subset (hips, legs,
spine, chest, neck, head, shoulders, arms, hands), so AFI compares across
the MM and LL skeletons.

Older variants stay in `fidelity_metrics.json` for comparison: `afi_v3`
(mean of the first three components) and `afi_old` (one 26-D cosine over
`[‖ω‖, ee distance]`). AFI5 replaced them because one high-variance channel
dominated them (`r(afi_v3, afi_ee_vel) ≈ 0.99`). Averaging separate cosines
removes that scale effect. `afi_chain_lag` is the most independent
component (`r ≈ 0.05` with `afi_ee_vel`).

### AFI is a lag-zero cross-correlation

The cosine of two flattened signals equals the normalised cross-correlation
at lag zero:

```
AFI term = NCC(0) = Σ_t f(t)·g(t) / (‖f‖₂ ‖g‖₂)
```

The full cross-correlation is a function of the lag `τ`. We take one sample
of it. Because the inputs are magnitudes, the score does not depend on the
sign of a movement (an arm swing the wrong way still matches its speed
envelope). It does depend on timing: a phase offset lowers it. We keep lag
zero on purpose. The policy follows the reference clock through its phase
input, so the signals are already aligned, and a drift from the reference is
a fault we want to see. A phase-tolerant variant would take
`max_τ NCC(τ)` over a bounded lag range (FFT, `O(N log N)`).

### MotionLife

`validation/motionlife.py` searches the best phase lag in ±0.25 s, then
averages 8 sub-scores in [0, 1]: joint-dynamics pattern, FFT rhythm, foot
contact F1, foot slip, end-effector position, end-effector orientation,
inter-segment overlap, and anti-jitter. A kernel variant computes one cosine
over a multiscale feature map. MotionLife correlates with AFI5 at
r = 0.61 (CPU) and 0.52 (Unity). It costs more but explains which aspect
failed.
