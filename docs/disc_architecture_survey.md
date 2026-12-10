# Motion Discriminator Architecture Survey (2021-2025)

## Key Finding

**Every published method uses a feedforward MLP discriminator.** The temporal context problem is solved at the **input level** (more frames), not the architecture level (RNN/attention). MLPs are JIT-friendly, fast, and sufficient when given enough temporal input.

## Architecture Comparison

| Method | Year | Disc Input | Frames | Architecture | Key Innovation |
|--------|------|-----------|--------|-------------|----------------|
| AMP | 2021 | (s, s') | 2 | MLP 1024-512 | GAN on state transitions |
| ASE | 2022 | (s, s') + z | 2 | MLP 1024-512 | Latent skill conditioning |
| CALM | 2023 | (s, s') + z | 2 | MLP 1024-512 | Conditional encoder |
| PHC | 2023 | (s, s') | 2 | MLP 1024-512 | Hybrid reward (disc secondary) |
| MimicKit | 2023 | (s, s') | 2 | MLP + replay | Replay buffer, logit reg |
| ADD | 2025 | displacement | 2 | MLP 1024-512 | Zero-vector positive target |
| **ProtoMotions** | **2024** | **8-frame history** | **8** | **MLP 1024-512** | **Multi-frame flat MLP** |

## ProtoMotions (Recommended Upgrade Path)

ProtoMotions (Tessler et al., 2024, NVIDIA) is the most relevant architecture:

- **8 consecutive frames** flattened as discriminator input (not just 2)
- Same MLP architecture (1024, 512) — just 4× wider input
- Gives discriminator access to velocity, acceleration, AND jerk
- **Mixed precision variant**: `[1, 2, 3, 4, 8, 16, 32]` frame offsets — 4 recent + decimated older frames. Covers ~52 timesteps in only 7 stored frames.

Key ProtoMotions parameters vs our setup:
| Parameter | ProtoMotions | Ours |
|-----------|-------------|------|
| Disc history frames | 8 | 2 |
| Disc replay buffer | 200,000 | 50,000 |
| Disc logit decay | 0.01 | 0.05 |
| Batch size | 8192-16384 | 512 |

## Expected Impact on Our Failures

**Wounded (temporal aliasing):** With 8 frames, the discriminator can detect the subtle limp pattern over time vs just standing still. Even though individual frames are 97.3% similar, an 8-frame trajectory has more discriminative structure.

**Fashion (loop seam):** With 8 frames, the velocity spike at the loop boundary is 1/8 of the input, diluting its impact. Combined with loop smoothing, this should eliminate the issue.

## Implementation Plan

1. Store last 8 AMP observations in a ring buffer per environment (in `state.info`)
2. Flatten `[obs(t-7), ..., obs(t)]` as discriminator input
3. Precompute 8-frame windows from reference motion in `AMPDataset`
4. Change discriminator input dim from `2 * obs_dim` to `8 * obs_dim`
5. No changes to loss functions or training loop

Files to modify:
- `amp_obs.py` — history buffer management
- `amp_dataset.py` — precompute N-frame windows from reference
- `amp_imitation.py` — store history in `state.info`, provide N-frame obs
- `networks.py` — adjust input dim (already parameterized)
- Hydra configs — add `amp.disc_history_frames: 8`

## Other Quick Wins from Survey

1. **Exclude loop-boundary transitions** from expert sampling (already partially done for multi-clip, extend to single-clip loop)
2. **Increase replay buffer** from 50k to 200k
3. **Reduce disc_logit_reg** from 0.05 to 0.01 (ProtoMotions default)
