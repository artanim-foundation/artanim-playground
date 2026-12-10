# Feature: Style-Conditioned Controller

## Goal

Train a single policy that can produce different locomotion styles (Neutral, Angry, Drag, Fashion, Happy, Relaxed, Sad) controlled by a one-hot style vector at inference time. The style input should compose with existing task environments (Joystick, GoToTarget, standalone Imitation).

At runtime, the Unity controller sends a one-hot vector alongside joystick commands or target positions, and the character walks in the requested style.

## Current Architecture

Our AMP pipeline trains with multiple motion clips concatenated into a single dataset. The discriminator sees transitions from all styles mixed together and learns a single "looks realistic" signal. The policy converges to an average style — it cannot distinguish or reproduce individual styles on demand.

**Key files:**
- `agents/amp/networks.py` — `AMPDiscriminator` MLP, takes `amp_obs` (state transitions)
- `agents/amp/losses.py` — Style reward (softplus/MimicKit), discriminator loss + gradient penalty
- `artichar/amp_dataset.py` — `AMPDataset` precomputes transitions, `motion_boundaries` tracks clip boundaries
- `artichar/amp_wrapper.py` — `AMPWrapper` computes `amp_obs` for any Imitation-based env
- `learning/conf/motion/walkcycle_all_mm_mink.yaml` — Lists 7 CSV motion files

**Current motion clips (7 styles):**
1. WalkCycleNeutral
2. WalkCycleAngry
3. WalkCycleDrag
4. WalkCycleFashion
5. WalkCycleHappy
6. WalkCycleRelaxed
7. WalkCycleSad

---

## Literature Survey

### Approach A: Multi-AMP (Vollenweider et al., ICRA 2023)

**Paper:** [Advanced Skills through Multiple Adversarial Motion Priors in Reinforcement Learning](https://arxiv.org/abs/2203.14912)

**Method:** One discriminator per motion style, each with its own expert buffer. A one-hot command selects the active discriminator. The policy receives the one-hot alongside proprioceptive observations. Style reward comes from the selected discriminator only.

**Pros:**
- Proven on real hardware (ETH Zurich wheeled-legged robot)
- Clean separation — each discriminator specializes in one style
- Supports mixing data-driven and data-free skills

**Cons:**
- N discriminators = N x parameters, N x gradient computations per step
- No shared features between styles (can't learn "walking is walking, style is variation")
- No public code

### Approach B: CAMP — Conditional Adversarial Motion Priors (Huang et al., 2025)

**Paper:** [Learning Multi-Skill Legged Locomotion Using Conditional Adversarial Motion Priors](https://arxiv.org/abs/2509.21810)

**Method:** Single conditional discriminator receives `(amp_obs, skill_embedding)`. A separate skill discriminator learns embeddings from expert data. The policy receives both a one-hot skill vector and a continuous skill embedding extracted from the discriminator.

**Architecture:**
- Policy obs (48-dim): proprioception + one-hot skill vector + velocity command
- Discriminator input: state transitions (43-dim) conditioned on skill embedding
- Three reward components: task (velocity tracking), style (from conditional disc), skill (cosine similarity between predicted and target skill embeddings)
- Reward weights: task=1.5, style=1.0, skill=0.3

**Pros:**
- Single discriminator — shared features, better scaling
- Skill embedding provides continuous interpolation between styles
- Cosine similarity reward encourages the policy to actually differentiate styles

**Cons:**
- Additional skill discriminator network adds complexity
- Skill embeddings may collapse if styles are too similar
- No public code

### Approach C: ASE / CALM / C-ASE (Peng et al., SIGGRAPH 2022-2023)

**Papers:**
- [ASE: Large-Scale Reusable Adversarial Skill Embeddings](https://arxiv.org/abs/2205.01906) — [Code](https://github.com/nv-tlabs/ASE)
- [CALM: Conditional Adversarial Latent Models](https://arxiv.org/abs/2305.02195) — [Code](https://github.com/NVlabs/CALM)
- [C-ASE: Conditional Adversarial Skill Embeddings](https://dl.acm.org/doi/10.1145/3610548.3618205) — [Code](https://github.com/Frank-ZY-Dou/CASE)

**Method:** Train a latent skill encoder (VAE/VQ-VAE) that maps motion clips to a continuous latent space. A low-level policy is conditioned on latent codes. A high-level policy selects codes for downstream tasks.

**Pros:**
- Most expressive — continuous blending, smooth transitions
- Scales to hundreds of diverse skills
- NVIDIA provides open-source implementations (Isaac Gym)

**Cons:**
- Two-stage training pipeline (encoder + downstream)
- Requires Isaac Gym (not MJX/Brax compatible without significant porting)
- Overkill for 7 similar walking styles

### Approach D: NCP — Neural Categorical Priors (Zhu et al., SIGGRAPH 2023)

**Paper:** [Neural Categorical Priors for Physics-Based Character Control](https://arxiv.org/abs/2308.07200) — [Code](https://github.com/Tencent-RoboticsX/NCP)

**Method:** VQ-VAE discrete information bottleneck compresses motion into categorical codes. "Prior shifting" adjusts the code distribution for downstream tasks via curiosity-driven RL.

**Pros:**
- Discrete codes naturally map to distinct skills
- Prior shifting enables task-directed skill selection

**Cons:**
- Isaac Gym dependency, complex multi-stage pipeline
- Low code usage rates with VQ-VAE (capacity issues)

### Approach E: Gait-Conditioned RL (Peng et al., 2025)

**Paper:** [Gait-Conditioned RL with Multi-Phase Curriculum for Humanoid Locomotion](https://arxiv.org/abs/2505.20619)

**Method:** One-hot gait ID appended to observations. Reward routing dynamically activates gait-specific reward terms based on gait ID. No discriminator — uses hand-crafted reward terms per gait.

**Pros:**
- Simplest architecture — just one-hot in obs + reward routing
- Proven on real Unitree G1 humanoid

**Cons:**
- Requires gait-specific hand-crafted rewards (we want to learn from data)
- Gait classification relies on manually defined velocity thresholds
- Not applicable when styles share the same gait pattern (all our clips are walks)

---

## Recommendation: Conditional Discriminator (CAMP-lite)

For our use case (7 walking styles, same skeleton, MJX/Brax pipeline), I recommend a simplified version of CAMP:

**Why not Multi-AMP:** 7 discriminators is wasteful when all styles are variations of walking. Shared features would help generalization.

**Why not ASE/CALM/NCP:** Too complex, Isaac Gym dependency, overkill for 7 similar styles.

**Why not gait-conditioned reward routing:** Our styles share the same gait pattern — the distinction is in motion quality, not reward structure.

**The recommended approach** appends a one-hot style vector to both the policy observations and the discriminator input. The discriminator learns "this transition looks like style X" rather than just "this transition looks real." The policy learns "when I see style X, I should move like this."

---

## Implementation Plan

### Phase 1: Style-Labeled AMPDataset

**File:** `artichar/amp_dataset.py`

The dataset already tracks `motion_boundaries` (where each CSV starts). Extend it to store a style label per transition.

```python
class AMPDataset:
    def __init__(self, ..., motion_boundaries, num_styles):
        # Existing: amp_observations shape (N, transition_dim)
        # New: style_labels shape (N,) — integer style index for each transition
        # New: style_one_hot shape (N, num_styles) — precomputed one-hot vectors
        self.style_labels = self._assign_style_labels(motion_boundaries, num_styles)
        self.num_styles = num_styles

    def _assign_style_labels(self, boundaries, num_styles):
        """Each frame between boundaries[i] and boundaries[i+1] gets label i."""
        labels = jp.zeros(total_frames, dtype=jp.int32)
        for i, (start, end) in enumerate(zip(boundaries, boundaries[1:] + [total_frames])):
            labels = labels.at[start:end].set(i)
        return labels[valid_transition_indices]

    def sample(self, rng, batch_size):
        """Returns (amp_obs, style_one_hot) tuple."""
        indices = jax.random.randint(rng, (batch_size,), 0, self.num_frames)
        return self.amp_observations[indices], self.style_one_hot[indices]

    def sample_style(self, rng, batch_size, style_idx):
        """Sample from a specific style only."""
        style_mask = self.style_labels == style_idx
        style_indices = jp.where(style_mask, size=self.num_frames)[0]
        sampled = jax.random.choice(rng, style_indices, shape=(batch_size,))
        return self.amp_observations[sampled]
```

### Phase 2: Conditional Discriminator

**File:** `agents/amp/networks.py`

Extend `AMPDiscriminator` to accept an optional style conditioning vector.

```python
class AMPDiscriminator(nn.Module):
    # Existing attributes...
    num_styles: int = 0  # 0 = unconditional (backward compatible)

    @nn.compact
    def __call__(self, amp_obs, style_one_hot=None, update_stats=True):
        x = amp_obs
        # ... existing normalization ...

        # Append style conditioning if provided
        if self.num_styles > 0 and style_one_hot is not None:
            x = jp.concatenate([x, style_one_hot], axis=-1)

        # ... existing MLP trunk + head ...
        return logit
```

The discriminator now learns per-style decision boundaries. Expert transitions labeled "Angry" should get high logits when conditioned on the "Angry" one-hot, and low logits when conditioned on "Happy."

### Phase 3: Style-Conditioned Loss

**File:** `agents/amp/losses.py`

Discriminator training pairs each expert transition with its true style label. Agent transitions get style labels from the environment (which style is currently commanded).

```python
def discriminator_loss_style(
    discriminator, disc_params,
    agent_amp_obs, agent_style_labels,
    expert_amp_obs, expert_style_labels,
    num_styles, ...
):
    agent_one_hot = jax.nn.one_hot(agent_style_labels, num_styles)
    expert_one_hot = jax.nn.one_hot(expert_style_labels, num_styles)

    agent_logits = discriminator.apply(
        disc_params, agent_amp_obs, style_one_hot=agent_one_hot, ...)
    expert_logits = discriminator.apply(
        disc_params, expert_amp_obs, style_one_hot=expert_one_hot, ...)

    # BCE + gradient penalty (same as existing, but with style conditioning)
    # ...
```

Style reward: the policy receives higher reward when its transitions match the commanded style according to the conditional discriminator.

### Phase 4: Environment Integration

**File:** `artichar/amp_wrapper.py`

`AMPWrapper.reset()` and `AMPWrapper.step()` need to propagate the current style label into `state.info`.

```python
class AMPWrapper:
    def reset(self, rng):
        state = self._env.reset(rng)
        # Sample random style if not set by outer env
        rng, style_rng = jax.random.split(rng)
        style_idx = jax.random.randint(style_rng, (), 0, self.num_styles)
        state.info['style_idx'] = style_idx
        state.info['style_one_hot'] = jax.nn.one_hot(style_idx, self.num_styles)
        # Store in amp_obs for discriminator
        state.info['amp_style'] = state.info['style_one_hot']
        return state
```

**Policy observations:** The style one-hot is appended to the policy's observation vector.

For Joystick: obs = [proprioception (98) + command (3) + style_one_hot (7)] = 108 dims
For GoToTarget: obs = [proprioception (98) + target (3) + style_one_hot (7)] = 108 dims
For standalone: obs = [proprioception (98) + style_one_hot (7)] = 105 dims

### Phase 5: Training Loop Integration

**File:** `agents/amp/train.py` + `learning/train_jax_amp.py`

The training loop needs to:
1. Pass style labels alongside amp_obs during discriminator updates
2. Store the current style command in rollout transitions
3. Optionally randomize style per episode or per time interval

### Phase 6: Config & Registration

**New config keys:**
```yaml
style:
  enable: true
  num_styles: 7
  style_names:
    - Neutral
    - Angry
    - Drag
    - Fashion
    - Happy
    - Relaxed
    - Sad
  randomize_per_episode: true   # Random style per episode during training
  randomize_interval: 0         # 0 = per episode, >0 = resample every N steps
```

**New envs:**
- `ArticharAMPStyleJoystickFlatTerrain`
- `ArticharAMPStyleGoToTargetFlatTerrain`
- `ArticharAMPStyleImitationFlatTerrain`

### Phase 7: Unity Integration

The ONNX model will have `num_styles` additional input dimensions. The Unity `ArticharController.cs` needs:

```csharp
// Style selection (0-6: Neutral, Angry, Drag, Fashion, Happy, Relaxed, Sad)
public int styleIndex = 0;

float[] GetObs(...) {
    // ... existing obs ...
    // Append one-hot style vector
    float[] styleOneHot = new float[numStyles];
    styleOneHot[styleIndex] = 1.0f;
    obs = obs.Concat(styleOneHot);
    return obs;
}
```

The `generate_unity_controller()` in `utils.py` needs to detect the style config and generate appropriate code.

---

## Key Design Decisions

### 1. One-hot vs learned embedding

**Decision: Start with one-hot, add learned embedding later if needed.**

One-hot is simpler, interpretable, and sufficient for 7 discrete styles. If we later want continuous blending (e.g., 30% Angry + 70% Relaxed), we can add a style embedding layer that maps one-hot → learned embedding space. The one-hot input can also be used directly as a soft probability vector for blending.

### 2. Single conditional discriminator vs per-style discriminators

**Decision: Single conditional discriminator.**

- Memory efficient (1 discriminator vs 7)
- Shares learned features across styles (all are walks)
- Scales to more styles without linear parameter growth
- The style one-hot breaks the input symmetry so the discriminator can specialize

### 3. Style randomization during training

**Decision: Random style per episode.**

During training, each environment instance samples a random style at episode start. This ensures the policy sees all styles equally. The discriminator receives the ground-truth style label for each expert sample and the commanded style for agent samples.

### 4. Style label in discriminator: input conditioning vs output head

**Decision: Input conditioning (concatenate one-hot to input).**

Alternative: N-headed discriminator (shared trunk, per-style output heads). Input conditioning is simpler and allows the style signal to influence all layers.

### 5. Backward compatibility

**Decision: `num_styles=0` means unconditional (existing behavior).**

All existing experiments and checkpoints continue to work. The conditional pathway is only activated when `style.enable=true` in config.

---

## Risks and Mitigations

| Risk | Impact | Mitigation |
|------|--------|------------|
| Mode collapse: policy ignores style input | Style differences disappear | Add style classification auxiliary loss on policy outputs |
| Discriminator can't distinguish similar styles | Weak style signal | Increase discriminator capacity, add style-specific gradient penalty |
| Training instability from style conditioning | Divergence | Warm up with unconditional training first, then enable style conditioning |
| One-hot creates discontinuous control | Sudden transitions | Allow soft one-hot (probability distribution) at inference time |
| 7 additional obs dimensions increase obs space | Minor training impact | Negligible — 7 dims out of 100+ total |

---

## Validation Plan

1. **Style discrimination accuracy**: After training, freeze the policy and run rollouts with each style. Feed transitions into the discriminator conditioned on all 7 styles. The correct style should produce the highest logit.

2. **Visual inspection**: Render videos of each style and compare qualitatively to the reference clips.

3. **Style blending test**: At inference, use soft one-hot (e.g., [0.5, 0.5, 0, 0, 0, 0, 0] for Neutral-Angry blend) and verify smooth interpolation.

4. **Task performance**: Verify that style conditioning doesn't degrade joystick tracking or target reaching performance.

---

## References

- [AMP: Adversarial Motion Priors](https://arxiv.org/abs/2104.02180) (Peng et al., 2021)
- [Multi-AMP: Advanced Skills through Multiple Adversarial Motion Priors](https://arxiv.org/abs/2203.14912) (Vollenweider et al., 2022)
- [CAMP: Conditional Adversarial Motion Priors](https://arxiv.org/abs/2509.21810) (Huang et al., 2025)
- [ASE: Adversarial Skill Embeddings](https://arxiv.org/abs/2205.01906) (Peng et al., 2022) — [Code](https://github.com/nv-tlabs/ASE)
- [CALM: Conditional Adversarial Latent Models](https://arxiv.org/abs/2305.02195) (Tessler et al., 2023) — [Code](https://github.com/NVlabs/CALM)
- [C-ASE: Conditional Adversarial Skill Embeddings](https://dl.acm.org/doi/10.1145/3610548.3618205) (Dou et al., 2023) — [Code](https://github.com/Frank-ZY-Dou/CASE)
- [NCP: Neural Categorical Priors](https://arxiv.org/abs/2308.07200) (Zhu et al., 2023) — [Code](https://github.com/Tencent-RoboticsX/NCP)
- [Gait-Conditioned RL](https://arxiv.org/abs/2505.20619) (Peng et al., 2025)
- [amp-rsl-rl](https://github.com/ami-iit/amp-rsl-rl) (reference implementation)
- [MimicKit](https://github.com/xbpeng/MimicKit) (replay buffer, regularization)
