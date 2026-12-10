# Comparison — All 8 Reference Motions (MM + LL, All Methods)
This comparison uses the 48 canonical experiments in `validation/experiments_config.py` (6 categories × 8 motions).
These runs feed:
- `validation/generate_comparison_plots.py` -> `validation/deepmimic/results/combined/{Motion}_vertical.png`, `{Motion}_ee_distance.png`, `{Motion}_metrics.png`, `summary_4way.png`, `summary_cpu_vs_unity.png`
- `validation/generate_cross_correlation_figures.py` -> `validation/deepmimic/results/combined/cross_correlation_*.png`, `per_joint_*.png`, `joint_angle_profiles_*.png`
- `validation/generate_skeleton_heatmap.py` -> `validation/deepmimic/results/combined/skeleton_*.png`
- `validation/generate_biomechanics_figures.py` -> `validation/deepmimic/results/combined/sagittal_combined_*.png`, `foot_skating_comparison.png`
- `validation/generate_paper_figures.py` (multi-motion Fig3 blocks) -> `validation/deepmimic/results/paper/fig3_*_{LL,MM}*.png`

## DM-MM
| Motion | Log Run | Checkpoint (.onnx under logs/.../checkpoints) | Unity Scene |
|---|---|---|---|
| Neutral | `logs/ArticharDeepMimicImitationFlatTerrain-20260326-170756-release-DM-MM-WalkCycleNeutral/` | `20260326-173258-ArticharDeepMimicImitationFlatTerrain-20251001_WalkCycleNeutral_MM_mink-20251001_WalkCycleNeutral_MM_mink.onnx` | `unity_physics_controller/Assets/Scenes/DeepMimic-ArticharDeepMimicImitationFlatTerrain-20260326-170756-release-DM-MM-WalkCycleNeutral.unity` |
| Angry | `logs/ArticharDeepMimicImitationFlatTerrain-20260326-173340-release-DM-MM-WalkCycleAngry/` | `20260326-180026-ArticharDeepMimicImitationFlatTerrain-20251007_WalkCycleAngry_MM_mink-20251007_WalkCycleAngry_MM_mink.onnx` | `unity_physics_controller/Assets/Scenes/DeepMimic-ArticharDeepMimicImitationFlatTerrain-20260326-173340-release-DM-MM-WalkCycleAngry.unity` |
| Drag | `logs/ArticharDeepMimicImitationFlatTerrain-20260326-180117-release-DM-MM-WalkCycleDrag/` | `20260326-183020-ArticharDeepMimicImitationFlatTerrain-20251007_WalkCycleDrag_MM_mink-20251007_WalkCycleDrag_MM_mink.onnx` | `unity_physics_controller/Assets/Scenes/DeepMimic-ArticharDeepMimicImitationFlatTerrain-20260326-180117-release-DM-MM-WalkCycleDrag.unity` |
| Fashion | `logs/ArticharDeepMimicImitationFlatTerrain-20260327-080151-release-DM-MM-WalkCycleFashion-robust/` | `20260327-084758-ArticharDeepMimicImitationFlatTerrain-20251007_WalkCycleFashion_MM_mink-20251007_WalkCycleFashion_MM_mink.onnx` | `unity_physics_controller/Assets/Scenes/DeepMimic-ArticharDeepMimicImitationFlatTerrain-20260327-080151-release-DM-MM-WalkCycleFashion-robust.unity` |
| Happy | `logs/ArticharDeepMimicImitationFlatTerrain-20260326-185709-release-DM-MM-WalkCycleHappy/` | `20260326-192804-ArticharDeepMimicImitationFlatTerrain-20251007_WalkCycleHappy_MM_mink-20251007_WalkCycleHappy_MM_mink.onnx` | `unity_physics_controller/Assets/Scenes/DeepMimic-ArticharDeepMimicImitationFlatTerrain-20260326-185709-release-DM-MM-WalkCycleHappy.unity` |
| Relaxed | `logs/ArticharDeepMimicImitationFlatTerrain-20260326-192844-release-DM-MM-WalkCycleRelaxed/` | `20260326-195545-ArticharDeepMimicImitationFlatTerrain-20251007_WalkCycleRelaxed_MM_mink-20251007_WalkCycleRelaxed_MM_mink.onnx` | `unity_physics_controller/Assets/Scenes/DeepMimic-ArticharDeepMimicImitationFlatTerrain-20260326-192844-release-DM-MM-WalkCycleRelaxed.unity` |
| Sad | `logs/ArticharDeepMimicImitationFlatTerrain-20260326-195624-release-DM-MM-WalkCycleSad/` | `20260326-202857-ArticharDeepMimicImitationFlatTerrain-20251007_WalkCycleSad_MM_mink-20251007_WalkCycleSad_MM_mink.onnx` | `unity_physics_controller/Assets/Scenes/DeepMimic-ArticharDeepMimicImitationFlatTerrain-20260326-195624-release-DM-MM-WalkCycleSad.unity` |
| Wounded | `logs/ArticharDeepMimicImitationFlatTerrain-20260326-202933-release-DM-MM-WalkCycleWounded/` | `20260326-205553-ArticharDeepMimicImitationFlatTerrain-20251007_WalkCycleWounded_MM_mink-20251007_WalkCycleWounded_MM_mink.onnx` | `unity_physics_controller/Assets/Scenes/DeepMimic-ArticharDeepMimicImitationFlatTerrain-20260326-202933-release-DM-MM-WalkCycleWounded.unity` |

## DM-LL
| Motion | Log Run | Checkpoint (.onnx under logs/.../checkpoints) | Unity Scene |
|---|---|---|---|
| Neutral | `logs/ArticharDeepMimicImitationFlatTerrain-20260319-182757-release-DM-LL-WalkCycleNeutral/` | `20260319-185909-ArticharDeepMimicImitationFlatTerrain-20251001_WalkCycleNeutral_LL_mink-20251001_WalkCycleNeutral_LL_mink.onnx` | `unity_physics_controller/Assets/Scenes/DeepMimic-ArticharDeepMimicImitationFlatTerrain-20260319-182757-release-DM-LL-WalkCycleNeutral.unity` |
| Angry | `logs/ArticharDeepMimicImitationFlatTerrain-20260319-185945-release-DM-LL-WalkCycleAngry/` | `20260319-192844-ArticharDeepMimicImitationFlatTerrain-20251002_WalkCycleAngry_LL_mink-20251002_WalkCycleAngry_LL_mink.onnx` | `unity_physics_controller/Assets/Scenes/DeepMimic-ArticharDeepMimicImitationFlatTerrain-20260319-185945-release-DM-LL-WalkCycleAngry.unity` |
| Drag | `logs/ArticharDeepMimicImitationFlatTerrain-20260319-192927-release-DM-LL-WalkCycleDrag/` | `20260319-195021-ArticharDeepMimicImitationFlatTerrain-20251002_WalkCycleDrag_LL_mink-20251002_WalkCycleDrag_LL_mink.onnx` | `unity_physics_controller/Assets/Scenes/DeepMimic-ArticharDeepMimicImitationFlatTerrain-20260319-192927-release-DM-LL-WalkCycleDrag.unity` |
| Fashion | `logs/ArticharDeepMimicImitationFlatTerrain-20260319-195055-release-DM-LL-WalkCycleFashion/` | `20260319-201128-ArticharDeepMimicImitationFlatTerrain-20251002_WalkCycleFashion_LL_mink-20251002_WalkCycleFashion_LL_mink.onnx` | `unity_physics_controller/Assets/Scenes/DeepMimic-ArticharDeepMimicImitationFlatTerrain-20260319-195055-release-DM-LL-WalkCycleFashion.unity` |
| Happy | `logs/ArticharDeepMimicImitationFlatTerrain-20260319-201200-release-DM-LL-WalkCycleHappy/` | `20260319-203208-ArticharDeepMimicImitationFlatTerrain-20251002_WalkCycleHappy_LL_mink-20251002_WalkCycleHappy_LL_mink.onnx` | `unity_physics_controller/Assets/Scenes/DeepMimic-ArticharDeepMimicImitationFlatTerrain-20260319-201200-release-DM-LL-WalkCycleHappy.unity` |
| Relaxed | `logs/ArticharDeepMimicImitationFlatTerrain-20260319-203254-release-DM-LL-WalkCycleRelaxed/` | `20260319-205315-ArticharDeepMimicImitationFlatTerrain-20251002_WalkCycleRelaxed_LL_mink-20251002_WalkCycleRelaxed_LL_mink.onnx` | `unity_physics_controller/Assets/Scenes/DeepMimic-ArticharDeepMimicImitationFlatTerrain-20260319-203254-release-DM-LL-WalkCycleRelaxed.unity` |
| Sad | `logs/ArticharDeepMimicImitationFlatTerrain-20260319-205347-release-DM-LL-WalkCycleSad/` | `20260319-211455-ArticharDeepMimicImitationFlatTerrain-20251008_WalkCycleSad_LL_mink-20251008_WalkCycleSad_LL_mink.onnx` | `unity_physics_controller/Assets/Scenes/DeepMimic-ArticharDeepMimicImitationFlatTerrain-20260319-205347-release-DM-LL-WalkCycleSad.unity` |
| Wounded | `logs/ArticharDeepMimicImitationFlatTerrain-20260319-211529-release-DM-LL-WalkCycleWounded/` | `20260319-213619-ArticharDeepMimicImitationFlatTerrain-20251008_WalkCycleWounded_LL_mink-20251008_WalkCycleWounded_LL_mink.onnx` | `unity_physics_controller/Assets/Scenes/DeepMimic-ArticharDeepMimicImitationFlatTerrain-20260319-211529-release-DM-LL-WalkCycleWounded.unity` |

## AMP-MM
| Motion | Log Run | Checkpoint (.onnx under logs/.../checkpoints) | Unity Scene |
|---|---|---|---|
| Neutral | `logs/20260402-233243-sweep-dropout03-Neutral/` | `N/A (fidelity uses validation/deepmimic/results artifacts)` | `unity_physics_controller/Assets/Scenes/AMP-20260402-233243-sweep-dropout03-Neutral.unity` |
| Angry | `logs/20260319-194923-release-AMP-MM/` | `AMP-20260319-194923-release-AMP-MM.onnx` | `unity_physics_controller/Assets/Scenes/AMP-20260319-194923-release-AMP-MM.unity` |
| Drag | `logs/20260319-202206-release-AMP-MM/` | `20260319-204809-ArticharAMPImitationFlatTerrain-20251001_WalkCycleNeutral_MM_mink-20251007_WalkCycleDrag_MM_mink.onnx` | `unity_physics_controller/Assets/Scenes/AMP-20260319-202206-release-AMP-MM.unity` |
| Fashion | `logs/20260403-011213-hybrid03-Fashion/` | `N/A (fidelity uses validation/deepmimic/results artifacts)` | `unity_physics_controller/Assets/Scenes/AMP-20260403-011213-hybrid03-Fashion.unity` |
| Happy | `logs/20260319-211436-release-AMP-MM/` | `20260319-213958-ArticharAMPImitationFlatTerrain-20251001_WalkCycleNeutral_MM_mink-20251007_WalkCycleHappy_MM_mink.onnx` | `unity_physics_controller/Assets/Scenes/AMP-20260319-211436-release-AMP-MM.unity` |
| Relaxed | `logs/20260319-214043-release-AMP-MM/` | `20260319-220628-ArticharAMPImitationFlatTerrain-20251001_WalkCycleNeutral_MM_mink-20251007_WalkCycleRelaxed_MM_mink.onnx` | `unity_physics_controller/Assets/Scenes/AMP-20260319-214043-release-AMP-MM.unity` |
| Sad | `logs/20260319-220714-release-AMP-MM/` | `20260319-223309-ArticharAMPImitationFlatTerrain-20251001_WalkCycleNeutral_MM_mink-20251007_WalkCycleSad_MM_mink.onnx` | `unity_physics_controller/Assets/Scenes/AMP-20260319-220714-release-AMP-MM.unity` |
| Wounded | `logs/20260331-001616-release-AMP-MM-hybrid/` | `20260331-005051-ArticharAMPImitationFlatTerrain-20251001_WalkCycleNeutral_MM_mink-20251007_WalkCycleWounded_MM_mink.onnx` | `unity_physics_controller/Assets/Scenes/AMP-20260331-001616-release-AMP-MM-hybrid.unity` |

## AMP-LL
| Motion | Log Run | Checkpoint (.onnx under logs/.../checkpoints) | Unity Scene |
|---|---|---|---|
| Neutral | `logs/20260401-233729-smoothLL-t005-Neutral/` | `N/A (fidelity uses validation/deepmimic/results artifacts)` | `unity_physics_controller/Assets/Scenes/AMP-20260401-233729-smoothLL-t005-Neutral.unity` |
| Angry | `logs/20260402-000559-smoothLL-t005-Angry/` | `N/A (fidelity uses validation/deepmimic/results artifacts)` | `unity_physics_controller/Assets/Scenes/AMP-20260402-000559-smoothLL-t005-Angry.unity` |
| Drag | `logs/20260402-003255-smoothLL-t005-Drag/` | `N/A (fidelity uses validation/deepmimic/results artifacts)` | `unity_physics_controller/Assets/Scenes/AMP-20260402-003255-smoothLL-t005-Drag.unity` |
| Fashion | `logs/-fashionLL-smooth-rn002-s42/` | `N/A (fidelity uses validation/deepmimic/results artifacts)` | `unity_physics_controller/Assets/Scenes/AMP--fashionLL-smooth-rn002-s42.unity` |
| Happy | `logs/20260402-012420-smoothLL-t005-Happy/` | `N/A (fidelity uses validation/deepmimic/results artifacts)` | `unity_physics_controller/Assets/Scenes/AMP-20260402-012420-smoothLL-t005-Happy.unity` |
| Relaxed | `logs/20260402-014928-smoothLL-t005-Relaxed/` | `N/A (fidelity uses validation/deepmimic/results artifacts)` | `unity_physics_controller/Assets/Scenes/AMP-20260402-014928-smoothLL-t005-Relaxed.unity` |
| Sad | `logs/20260402-021458-smoothLL-t005-Sad/` | `N/A (fidelity uses validation/deepmimic/results artifacts)` | `unity_physics_controller/Assets/Scenes/AMP-20260402-021458-smoothLL-t005-Sad.unity` |
| Wounded | `logs/20260402-024115-smoothLL-t005-Wounded/` | `N/A (fidelity uses validation/deepmimic/results artifacts)` | `unity_physics_controller/Assets/Scenes/AMP-20260402-024115-smoothLL-t005-Wounded.unity` |

## ADD-MM
| Motion | Log Run | Checkpoint (.onnx under logs/.../checkpoints) | Unity Scene |
|---|---|---|---|
| Neutral | `logs/20260410-124838-ar3-ADD-MM-winner-neutral/` | `N/A (fidelity uses validation/deepmimic/results artifacts)` | `unity_physics_controller/Assets/Scenes/AMP-20260410-124838-ar3-ADD-MM-winner-neutral.unity` |
| Angry | `logs/20260410-130627-ar3-ADD-MM-winner-angry/` | `N/A (fidelity uses validation/deepmimic/results artifacts)` | `unity_physics_controller/Assets/Scenes/AMP-20260410-130627-ar3-ADD-MM-winner-angry.unity` |
| Drag | `logs/20260410-132412-ar3-ADD-MM-winner-drag/` | `N/A (fidelity uses validation/deepmimic/results artifacts)` | `unity_physics_controller/Assets/Scenes/AMP-20260410-132412-ar3-ADD-MM-winner-drag.unity` |
| Fashion | `logs/20260410-034843-ar3-ADD-MM-full--fashion/` | `N/A (fidelity uses validation/deepmimic/results artifacts)` | `unity_physics_controller/Assets/Scenes/AMP-20260410-034843-ar3-ADD-MM-full--fashion.unity` |
| Happy | `logs/20260410-140040-ar3-ADD-MM-winner-happy/` | `N/A (fidelity uses validation/deepmimic/results artifacts)` | `unity_physics_controller/Assets/Scenes/AMP-20260410-140040-ar3-ADD-MM-winner-happy.unity` |
| Relaxed | `logs/20260410-141836-ar3-ADD-MM-winner-relaxed/` | `N/A (fidelity uses validation/deepmimic/results artifacts)` | `unity_physics_controller/Assets/Scenes/AMP-20260410-141836-ar3-ADD-MM-winner-relaxed.unity` |
| Sad | `logs/20260410-143653-ar3-ADD-MM-winner-sad/` | `N/A (fidelity uses validation/deepmimic/results artifacts)` | `unity_physics_controller/Assets/Scenes/AMP-20260410-143653-ar3-ADD-MM-winner-sad.unity` |
| Wounded | `logs/20260410-145514-ar3-ADD-MM-winner-wounded/` | `N/A (fidelity uses validation/deepmimic/results artifacts)` | `unity_physics_controller/Assets/Scenes/AMP-20260410-145514-ar3-ADD-MM-winner-wounded.unity` |

## ADD-LL
| Motion | Log Run | Checkpoint (.onnx under logs/.../checkpoints) | Unity Scene |
|---|---|---|---|
| Neutral | `logs/20260410-124839-ar3-ADD-LL-winner-neutral/` | `N/A (fidelity uses validation/deepmimic/results artifacts)` | `unity_physics_controller/Assets/Scenes/AMP-20260410-124839-ar3-ADD-LL-winner-neutral.unity` |
| Angry | `logs/20260410-130650-ar3-ADD-LL-winner-angry/` | `N/A (fidelity uses validation/deepmimic/results artifacts)` | `unity_physics_controller/Assets/Scenes/AMP-20260410-130650-ar3-ADD-LL-winner-angry.unity` |
| Drag | `logs/20260410-132451-ar3-ADD-LL-winner-drag/` | `N/A (fidelity uses validation/deepmimic/results artifacts)` | `unity_physics_controller/Assets/Scenes/AMP-20260410-132451-ar3-ADD-LL-winner-drag.unity` |
| Fashion | `logs/20260410-134352-ar3-ADD-LL-winner-fashion/` | `N/A (fidelity uses validation/deepmimic/results artifacts)` | `unity_physics_controller/Assets/Scenes/AMP-20260410-134352-ar3-ADD-LL-winner-fashion.unity` |
| Happy | `logs/20260410-140236-ar3-ADD-LL-winner-happy/` | `N/A (fidelity uses validation/deepmimic/results artifacts)` | `unity_physics_controller/Assets/Scenes/AMP-20260410-140236-ar3-ADD-LL-winner-happy.unity` |
| Relaxed | `logs/20260410-142036-ar3-ADD-LL-winner-relaxed/` | `N/A (fidelity uses validation/deepmimic/results artifacts)` | `unity_physics_controller/Assets/Scenes/AMP-20260410-142036-ar3-ADD-LL-winner-relaxed.unity` |
| Sad | `logs/20260410-143858-ar3-ADD-LL-winner-sad/` | `N/A (fidelity uses validation/deepmimic/results artifacts)` | `unity_physics_controller/Assets/Scenes/AMP-20260410-143858-ar3-ADD-LL-winner-sad.unity` |
| Wounded | `logs/20260410-044709-ar3-ADD-LL-full--wounded/` | `N/A (fidelity uses validation/deepmimic/results artifacts)` | `unity_physics_controller/Assets/Scenes/AMP-20260410-044709-ar3-ADD-LL-full--wounded.unity` |
