# AMP Training Insights & Future Directions

Research compiled from @AlecSaysThings (mixed precision frame history, PARC for AMP), michaelx.io/blog/firstpaper.html (PARC paper), and NVlabs/ProtoMotions.

---

## 1. Mixed Precision Frame History (@AlecSaysThings)

### Key Finding
Standard observation history (N consecutive frames) limits temporal context. A **mixed precision approach** gives far better results:

- **4 recent frames** (every step) — high resolution for current dynamics
- **12 decimated frames** (every 4th step) — low resolution for longer context
- Total: 16 stored frames covering **~52 timesteps** into the past

### Results
- Better stride length vs equal-spaced 8 or 16 frame history
- No jitter (unlike naive 32-frame history)
- Less rigid movement, more natural locomotion
- Trains faster (3h vs 9h for comparable quality)

### Chen Tessler's (ProtoMotions author) Generalization
Use `Union[int, list[int]]` for history steps:
```python
# Instead of: history_steps=8 (last 8 frames)
# Use: history_steps=[1, 2, 3, 4, 8, 16, 32]
```
- Gives arbitrary gaps in history
- Works for both past (history) and **future (anticipation for tracking)**
- Validated: 30 min training on 5090, 4k envs, 16k batch size

### VRAM Optimization
The decimated buffer only updates every N steps (not every step), reducing memory:
- Only stores 16 frames to cover 52 timesteps
- Allows higher env count and batch size on limited VRAM
- Trade-off: "historical freshness" vs batch size

### Applicability to Our Setup
**Current**: `obs_history_len=3` and `action_history_len=3` in our Artichar config — very limited context.

**Proposed changes**:
1. Increase `obs_history_len` to 16 with mixed precision sampling
2. Store frames at indices `[0, 1, 2, 3, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128]` (4 recent + 12 decimated)
3. Or use ProtoMotions' `StateHistoryBuffer` approach with configurable `history_steps: list[int]`

---

## 2. PARC: Physics-based Augmentation with RL for Character Controllers

### What PARC Is
A self-consuming generative framework (SIGGRAPH 2025) that jointly trains:
1. **Kinematic motion generator** (terrain-conditioned diffusion model)
2. **Physics-based tracking controller** (DeepMimic-style RL)

Starting from just **14 minutes of parkour mocap**, PARC iteratively generates thousands of diverse, physics-validated motions through a 4-stage loop.

### The PARC Loop
```
D^0 (14min mocap + 50 spatial augmentations)
  → Train diffusion model G^1 on D^0
  → Generate new kinematic motions M̃^1 for procedural terrains
  → Train physics tracker π^1 on D^0 ∪ M̃^1
  → Record physically-corrected motions M^1
  → D^1 = D^0 ∪ M^1
  → Repeat 3-4 iterations
```

### Data Augmentation Mechanisms
1. **Spatial**: Random rotation, X/Y scaling, terrain height variation
2. **Mirroring**: Automatic left/right flip doubles dataset
3. **Terrain variation**: Boxes, stairs, paths with ±3m elevation
4. **Quality filtering**: Generate 32 candidates per terrain, keep top-4 by heuristic
5. **Hesitation removal**: Auto-clean stationary segments

### Why PARC Beats Raw AMASS for AMP
| Aspect | AMASS | PARC |
|--------|-------|------|
| Environment | Flat ground assumed | Complex terrain with elevation |
| Physics validity | Kinematic only | **Physics-corrected in simulation** |
| Contact labels | Missing/noisy | **Validated through tracking** |
| Diversity control | Fixed dataset | **Growing through iterations** |
| AMP suitability | General locomotion | **Terrain-aware agility skills** |

### @AlecSaysThings' PARC Results
- Retargeted PARC motions + augmentation → ~10k diverse parkour motions
- AMP trained on these after only 500 epochs at 2500 envs showed **solid results**
- Motions include elevation differences → agent learns **mid-air recovery**
- "Infinitely better than the raw AMASS set"

---

## 3. ProtoMotions (NVlabs) Architecture Insights

### Observation Design: StateHistoryBuffer
ProtoMotions stores history as raw 4D tensors (ONNX-compatible):
- Shape: `[num_envs, num_history_steps + 1, ...]`
- Dual storage for asymmetric actor-critic (clean + noisy buffers)
- Default: **8 historical steps** for AMP discriminator

### AMP Discriminator Design
- **Architecture**: MLP 1024→512→1
- **Input**: `historical_max_coords_obs` (8 frames of max-coordinate obs)
- **Replay buffer**: 200,000 frames, keep_prob=0.01
- **Loss**: 3-source (expert + agent + replay), grad penalty on expert only
- **Regularization**: weight_decay=0.0001, logit_weight_decay=0.01

### Key Training Parameters (vs Ours)
| Parameter | ProtoMotions | Our Setup |
|-----------|-------------|-----------|
| num_envs | 8192 | 2048 |
| batch_size | 8192-16384 | 512 |
| disc_batch_size | 4096 | (implicit) |
| disc_replay_size | 200,000 | 50,000 |
| disc_grad_penalty | 5.0 | 10.0 |
| disc_weight_decay | 0.0001 | 0.0001 |
| disc_logit_decay | 0.01 | 0.05 |
| actor LR | 2e-5 | 1e-4 |
| critic LR | 1e-4 | 1e-4 |
| disc LR | 1e-4 | 1e-4 |
| gradient_clip | 50.0 | (none) |
| history_steps | 8 | 3 |
| disc_architecture | 1024-512 | 1024-1024-512 |

### Prioritized Motion Sampling
ProtoMotions weights motions by training success:
- Success → decrease weight (already learned)
- Failure → keep/increase weight (needs more training)
- Prevents overfitting to easy motions

---

## 4. Recommendations for Our Training Setup

### Immediate Improvements (current experiments)

1. **Increase observation history** from 3 to 8-16 frames with mixed precision sampling
2. **Reduce actor learning rate** from 1e-4 to 2e-5 (ProtoMotions finding)
3. **Add gradient clipping** at 50.0 (stabilizes training)
4. **Increase replay buffer** from 50k to 200k
5. **Lower disc_logit_reg** from 0.05 to 0.01 (ProtoMotions default)
6. **Use 2-layer discriminator** (1024-512) instead of 3-layer (1024-1024-512) — simpler is better per exp3 results

### Medium-Term (next experiment cycle)

7. **Implement prioritized motion sampling** — weight motions by tracking success
8. **Increase batch size** from 512 to 2048+ (ProtoMotions uses 8192-16384)
9. **Separate actor/critic learning rates** (actor: 2e-5, critic: 1e-4)
10. **Add mixed-precision frame history** to AMP discriminator input

### Future Feature: PARC-Generated Motion Pipeline

11. **Integrate PARC datasets** from HuggingFace (`mxucg/PARC`)
12. **Add terrain-conditioned training** with heightmap observations
13. **Motion quality filtering** — physics-validated motions only
14. **Iterative dataset growth** — PARC loop for custom character motions
15. **Hybrid AMASS+PARC** — basic locomotion from AMASS, agility from PARC

---

## 5. Future Feature: Training from PARC-Generated Motions

### Architecture Overview
```
PARC Motions (HuggingFace)
  ↓ retarget to Artichar skeleton
Motion Dataset (SMPL → Artichar)
  ↓ convert to CSV (qpos, qvel)
AMP Dataset (amp_dataset.py)
  ↓ + terrain heightmaps
Terrain-Aware AMP Training
  ↓ discriminator sees (obs_history, terrain_local)
  ↓ policy sees (obs, terrain_local, command)
Terrain-Aware Controller
  ↓ ONNX export
Unity Deployment (with terrain sensing)
```

### Implementation Steps

**Phase 1: PARC Motion Import**
- Download PARC dataset from HuggingFace
- Retarget SMPL motions to Artichar MM skeleton (using PyRoki/Mink)
- Convert to our CSV format (qpos, qvel per frame)
- Filter by tracking success rate

**Phase 2: Terrain-Conditioned Observation**
- Add `terrain_obs` component: local heightmap around character root
- Grid: 11x11, resolution 0.2m, covering 2.2m x 2.2m area
- Append to both policy observations and AMP discriminator input
- Encode terrain as `(height_samples - root_height)` relative values

**Phase 3: Terrain-Aware AMP Discriminator**
- Extend discriminator input: `[obs_history, terrain_local]`
- Train discriminator to distinguish (agent motion + terrain) vs (PARC motion + terrain)
- Each PARC motion is paired with its specific terrain heightmap

**Phase 4: Mixed Terrain Training**
- Procedural terrain generation during training
- Flat + stairs + slopes + boxes (like PARC)
- Curriculum: start flat, gradually increase terrain difficulty

### Expected Benefits
- Agent learns to navigate terrain (stairs, slopes, obstacles)
- Physics-validated motions prevent impossible reference poses
- Mid-air recovery from PARC's elevation-difference motions
- Far richer motion diversity than flat-ground AMASS

---

## Sources
- @AlecSaysThings Day 138, Day 142 (Feb 2026)
- @ChenTessler reply thread on mixed precision history
- [PARC Paper](https://arxiv.org/abs/2505.04002) (SIGGRAPH 2025)
- [PARC GitHub](https://github.com/mshoe/PARC)
- [michaelx.io/blog/firstpaper.html](https://michaelx.io/blog/firstpaper.html)
- [ProtoMotions GitHub](https://github.com/NVlabs/ProtoMotions)
- [PARC Datasets (HuggingFace)](https://huggingface.co/datasets/mxucg/PARC)
