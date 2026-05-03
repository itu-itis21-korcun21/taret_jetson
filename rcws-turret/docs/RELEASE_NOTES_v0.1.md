# Release Notes — v0.1 (Team Handoff)

**Tag:** `v0.1-handoff`
**Status:** demo-ready, engineering-ready, **not** production-ready
**Audience:** internal team

## Highlights

- First disciplined replacement of the legacy single-Colab workflow.
- Versioned ontology v002 with locked class definitions.
- Four-gate promotion process; gates 1–3 automated, gate 4 human-reviewed.
- Provenance audit + per-batch manifest contract.
- Leakage-safe split generator (groups by `video_id` and `cluster_id`).
- Hard-negative mining for bird/sky confusers.
- Unified CLI: `./rcws <subcommand>`.

## Shipped

| Component                                  | Surface                                             |
|--------------------------------------------|-----------------------------------------------------|
| Pipeline scripts                           | `scripts/*.py` (10 scripts)                         |
| Configs                                    | `configs/*.yaml` + `labeling_guide.md`              |
| Promotion gate enforcement                 | `scripts/check_promotion_gates.py`                  |
| Active-learning loop                       | `scripts/active_loop.py`, `compute_priority.py`     |
| End-to-end notebook (Colab)                | `notebooks/rcws_yolo26_v5_pipeline.ipynb`           |
| Unified CLI                                | `./rcws`                                            |
| Documentation                              | `README_final.md` + `docs/*` handoff package        |

## Did NOT ship in v0.1 (tracked in `TODO_ISSUES.md`)

- Helicopter class training data (0 labels).
- Bird class rebalance (still 89 labels).
- Turret-camera domain dataset.
- Legacy source provenance verification.
- `background_confuser` class enablement.
- CLIP-based semantic dedup.
- Automated slice-report generation.
- TensorRT INT8 calibration set.
- Production model on Jetson Orin Nano.

## Known limitations (with measured numbers)

- **The 0.877 baseline mAP is inflated.** Measured on the Mendeley test set (200 frames) with leak-safe inputs:
  - mAP@0.5 = **0.098** (vs. 0.877 claimed)
  - drone class: P=0.70, R=0.11, F1=0.20 (n_gt=184)
  - bird class: AP undefined — model emits no bird predictions
  - Confirms the inflation hypothesis quantitatively.
- **Dataset has 60% near-duplicates.** pHash dedup on the unified-Drive corpus (16,904 images) collapsed to 6,756 unique clusters. Any non-leak-safe split therefore cross-contaminates train/val/test.
- **Bird→drone confusion is severe.** Hard-negative mining on 398 bird images produced FP detections on 293 of them (75.4%). `slice_bird` Gate 3 (< 10%) currently fails by a wide margin.
- **ONNX/PyTorch parity is not yet within tolerance.** v3 export on 30 real drone frames: match_rate 0.91 (rule ≥ 0.95), max_score_delta 0.28 (rule ≤ 0.05). Verdict = REVIEW. Investigate NMS / preprocessing differences before TensorRT.
- **Class coverage gap.** unified_drive is 100% drone-class boxes (16,556 / 16,556). Mendeley adds 89 bird boxes. Helicopter and airplane classes are still empty in available data.
- `current_sources` in `approved_sources.yaml` mostly have `tier: null` and `audit_status: pending`. Treat current models as **research artifacts**, not deployable.
- Twitter/X and Telegram ingestion paths intentionally absent. Do not re-enable without legal sign-off.

## Compatibility

- Python ≥ 3.10
- `numpy < 2`, `opencv < 4.10` pinned (PyTorch wheel ABI). See `requirements.txt`.
- Jetson Orin Nano: not yet validated end-to-end at v0.1.

## Migration from v001 (legacy notebook)

- Old splits **unsafe**; regenerate with `./rcws split --manifest <new manifest>`.
- Old `CONF_THRS=0.28` invalidated; calibrate per model on val (see notebook step 9).
- Resume training from pretrained `yolo26s.pt`, **not** previous best (catastrophic forgetting risk).
