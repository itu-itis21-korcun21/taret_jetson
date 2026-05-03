# rcws-turret — v0.1 (Team Handoff)

ML data + training pipeline for Counter-UAS **detection** on Jetson Orin Nano.
This README is the entry point for the v0.1 handoff package. The full technical brief
remains `docs/RCWS_ML_Pipeline_v2.md`.

> **Scope boundary.** This repository covers detection, dataset discipline, validation,
> and deployment readiness. Engagement, fire-control, target prioritization, and aim
> cueing are **out of scope** for the artifacts in this package. The "operational gate"
> is a human-reviewed evaluation of detection persistence and false-positive rate on
> turret video — not an autonomous engagement test.

## What this repo solves (vs. legacy Colab notebook)

| Legacy problem                                       | Pipeline mechanism                                          | Status        |
|------------------------------------------------------|-------------------------------------------------------------|---------------|
| 89 bird labels vs 132K drones → bird FPs             | `mine_hard_negatives.py` + CC bird ingestion                | implemented   |
| Top-down train data vs ground-to-air deploy          | `data/raw/turret_captures/` + `slice_ground_to_air` gate    | manual collect|
| No dedup → inflated mAP                              | `dedup_pipeline.py` (pHash, optional CLIP)                  | implemented   |
| Split leakage from video frames                      | `generate_split.py` groups by `video_id`/`cluster_id`       | implemented   |
| No provenance → legal risk                           | `audit_provenance.py` + per-batch manifests                 | implemented   |
| `CONF_THRS=0.28` baked in                            | Notebook step 9 calibrates per-model on val set             | implemented   |
| Promotion by vibes                                   | `configs/promotion_gates.yaml` + `check_promotion_gates.py` | implemented   |

## Quick navigation

| You want to…                          | Read                                                          |
|---------------------------------------|---------------------------------------------------------------|
| Demo the pipeline                     | `docs/DEMO_RUNBOOK.md`                                        |
| Onboard onto the team                 | `docs/TEAM_HANDOFF.md`                                        |
| Verify a model promotion              | `docs/VALIDATION_CHECKLIST.md` + `configs/promotion_gates.yaml`|
| Understand dataset legal posture      | `docs/DATASET_GOVERNANCE.md` + `configs/approved_sources.yaml`|
| Know what's left                      | `TODO_ISSUES.md`, `docs/RELEASE_NOTES_v0.1.md`                |
| Plan Jetson deployment                | `docs/JETSON_DEPLOYMENT_READINESS.md`                         |
| Understand risks                      | `docs/RISK_REGISTER.md`                                       |

## Implemented vs. planned vs. manual

**Implemented (code lives in repo, runnable today):**
- Frame extraction with SSIM dedup (`scripts/extract_frames.py`)
- pHash dedup pipeline (`scripts/dedup_pipeline.py`)
- Hard-negative mining (`scripts/mine_hard_negatives.py`)
- Active-learning priority scoring (`scripts/compute_priority.py`)
- Train/val/test split with leakage guards (`scripts/generate_split.py`)
- Provenance audit (`scripts/audit_provenance.py`)
- Promotion-gate auto-check (`scripts/check_promotion_gates.py`)
- Dataset stats (`scripts/dataset_stats.py`)
- CC video downloader (`scripts/download_cc_videos.py`)
- Source manifest tooling (`scripts/make_source_manifest.py`)
- Active-loop session manager (`scripts/active_loop.py`)
- Unified CLI (`./rcws <subcommand>`)
- End-to-end Colab notebook (`notebooks/rcws_yolo26_v5_pipeline.ipynb`)

**Planned (config exists, data missing):**
- Helicopter class training (0 labels — bootstrap from CC)
- Bird class rebalance (target 5000+ labels)
- Turret-camera domain dataset (manual capture)
- `background_confuser` class enablement (≥500 labels)
- CLIP-based semantic dedup (commented in `requirements.txt`)
- Automated `slice_report.json` generation

**Manual process (no automation today, by design or by gap):**
- Turret video capture sessions
- Per-batch license verification before adding to `data/raw/`
- Operational gate (Emre, 30 min on turret — human-reviewed)
- ONNX → TensorRT export on Jetson
- Promotion symlink update after gates pass

## How to run

See `docs/DEMO_RUNBOOK.md` for the demo flow and `docs/USAGE.md` for the full CLI surface.
The 48-hour quick-start is in the original `README.md`.

## Promotion gates (summary)

A model ships only when **all four** gates pass:

1. **Aggregate** — `mAP ≥ previous`, `precision@0.5 ≥ 0.90`, `recall@0.5 ≥ 0.70`
2. **Per-class** — no `drone`/`airplane` regression > 2/3 AP; bird must improve; helicopter ≥ 0.40 once bootstrapped
3. **Slice** — `ground_to_air`, `bird`, `hard_neg`, `small_object` thresholds in `configs/promotion_gates.yaml`
4. **Operational** — human-reviewed 30-min turret evaluation (detection persistence + FP rate)

`scripts/check_promotion_gates.py` enforces gates 1–3; gate 4 is a checklist signed off by the model owner.

## Versioning rules

- `data/raw/` is **append-only** — never modify, never delete.
- Every training run records: data version, split version, ontology version, git commit, manifest hash.
- Git tracks: code, configs, notebooks. Git does **not** track: images, weights, manifests of bulk data.
- Drive mirrors: `data_versions/` and `models/`.
