# Demo checkpoints

Seven trained policies for the Neutral walk cycle, one per method and
skeleton. Each directory holds the best orbax step, the ONNX policy, its
`_metadata.json`, the training config, the archived metrics
(`reference_metrics.json`, `eval_cpu_metrics.json`, validation report) and
the MJCF + reference CSV it was trained on. The config and metadata point at
the MJCF and CSV in the same directory. Licence: CC BY-NC 4.0, see
[LICENSE.md](LICENSE.md).

| Directory | Method | Skeleton | Trainer config |
|---|---|---|---|
| `dm_mm_neutral` | DeepMimic | MM | `train_artichar_ppo.py` flags in `checkpoints/config.json` |
| `dm_ll_neutral` | DeepMimic | LL | `checkpoints/config.json` |
| `amp_mm_neutral` | AMP | MM | `release_amp_mm` (`checkpoints/hydra_config.yaml`) |
| `amp_ll_neutral` | AMP | LL (smoothed CSV) | `release_amp_ll_smooth` |
| `add_mm_neutral` | ADD | MM | `release_add_mm` |
| `add_ll_neutral` | ADD | LL (smoothed CSV) | `release_add_ll` |
| `joystick_mm_neutral` | DeepMimic Joystick (D4fix) | MM | `config.yaml` |

All seven use the P6 stiffness-fixed MJCF. The ADD runs predate the ADD
displacement fix (see `docs/artichar/training.md`), so a retrained ADD
policy may score slightly differently.

## Web viewer policies

`{dm,add}_{mm,ll}_<motion>` for the seven other walk styles (Angry, Drag,
Fashion, Happy, Relaxed, Sad, Wounded): 28 more DeepMimic and ADD policies,
trained like the Neutral ones on the P6 MJCF of each clip. With the four
Neutral DM and ADD policies, they are the 32 policies of the web viewer
(`web_viewer/`). These directories hold the ONNX policy, its `_metadata.json`,
the MJCF, the CSV and `eval_cpu_metrics.json`, without orbax checkpoints. All
28 survive the 10 s CPU replay (2026-10-22, Linux).

## Replay on CPU

```bash
uv run validation/eval_policy.py pretrained/dm_mm_neutral --output-dir /tmp/replay
uv run validation/eval_policy.py pretrained/joystick_mm_neutral \
  --commands validation/joystick_commands.json --output-dir /tmp/replay
```

`--output-dir` keeps the archived `eval_cpu_metrics.json` unchanged.

## Replay check (macOS, 2026-10-21)

10 s CPU rollout (MuJoCo C + onnxruntime) against the archived
`eval_cpu_metrics.json`.

| Run | Survival (archived / replay) | imitation_pos (archived) | imitation_pos (replay) | Δ |
|---|---|---|---|---|
| dm_mm_neutral | 1.00 / 1.00 | 0.9671 | 0.9671 | 0.0000 |
| dm_ll_neutral | 1.00 / 1.00 | 0.9559 | 0.9559 | 0.0000 |
| amp_mm_neutral | 1.00 / 1.00 | 0.8078 | 0.8078 | 0.0000 |
| amp_ll_neutral | 1.00 / 1.00 | 0.7593 | 0.7593 | 0.0000 |
| add_mm_neutral | 1.00 / 1.00 | 0.9492 | 0.9492 | 0.0000 |
| add_ll_neutral | 1.00 / 1.00 | 0.9375 | 0.9375 | 0.0000 |
| joystick_mm_neutral | 1.00 / 1.00 | 0.8733 | 0.8733 | 0.0000 |

- Survival: fraction of the rollout before the character falls.
- imitation_pos: DeepMimic joint position reward, `exp(-k * MSE)`, 1 is a
  perfect match with the reference.
- Pass rule: same survival and |Δ| ≤ 0.02.
