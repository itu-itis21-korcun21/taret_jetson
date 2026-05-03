# rcws-turret

ML pipeline for Albatron Dynamics' RCWS Counter-UAS detection on Jetson Orin Nano.
Implements the discipline laid out in `docs/RCWS_ML_Pipeline_v2.md` (aka the source brief).

## TL;DR of what this repo fixes

| Problem in current setup | Mechanism in this repo |
|--------------------------|------------------------|
| 89 bird labels vs 132K drones → bird FPs dominate | `scripts/mine_hard_negatives.py` + CC bird video ingestion |
| Top-down training data vs ground-to-air deployment | `data/raw/turret_captures/` + `slice_ground_to_air` gate |
| No dedup → inflated mAP | `scripts/dedup_pipeline.py` (pHash + optional CLIP) |
| Split leakage from video frames | `scripts/generate_split.py` groups by `video_id` / `cluster_id` |
| No provenance → legal risk | `scripts/audit_provenance.py` + per-batch manifests |
| CONF_THRS=0.28 on a weapon system | Notebook step 9 calibrates on val, targets precision ≥ 0.95 |
| Model promotion by vibes | `configs/promotion_gates.yaml` + `scripts/check_promotion_gates.py` |

## Repo layout

```
configs/        — data.yaml, ontology, gates, split policy, training config, labeling guide
scripts/        — 9 pipeline scripts (see table below)
notebooks/      — rcws_yolo26_v5_pipeline.ipynb (Colab end-to-end)
data/           — raw/, extracted/, dedup/, labeled/, splits/
models/         — production/ (symlinked current) and experiments/
active_learning/, hard_negatives/  — AL + hard-neg pools
docs/           — this file + pipeline_changelog.md
```

## Scripts

| Script | What it does |
|--------|--------------|
| `extract_frames.py` | Video → keyframes with 1fps + SSIM>0.92 dedup + per-video cap |
| `dedup_pipeline.py` | pHash clustering (+ optional CLIP), emits `kept_manifest.jsonl` |
| `compute_priority.py` | Score unlabeled frames for active learning (§10 scoring function) |
| `mine_hard_negatives.py` | Run current model on known negatives → every detection is an FP |
| `check_promotion_gates.py` | Gate 1-3 auto-check; exits 1 if any fails |
| `generate_split.py` | Train/val/test split with `video_id`/`cluster_id` integrity |
| `audit_provenance.py` | Verify every `data/raw/*/source_manifest.json` is valid |
| `download_cc_videos.py` | YouTube CC-licensed downloader (no Twitter/Telegram) |
| `dataset_stats.py` | Per-class + per-source distribution report |

## Quick-start (first 48 hours from the brief)

```bash
# Hour 0-2: record 30 min empty sky + 30 min with test drone from turret
# (manual — copy recordings into data/raw/turret_captures/session_YYYYMMDD/)

# Hour 2-4: run current model on turret footage, count FPs
python scripts/extract_frames.py data/raw/turret_captures/session_20260420 data/extracted/frames --category drone --fps 2.0
python scripts/mine_hard_negatives.py data/extracted/frames models/production/current --pool sky_confusers

# Hour 4-8: download 10 CC bird videos, extract, mine
python scripts/download_cc_videos.py --query "bird in flight" "kuş uçuşu" --out data/raw/youtube_cc_birds/session_20260420 --max 10 --category bird
python scripts/extract_frames.py data/raw/youtube_cc_birds/session_20260420 data/extracted/frames --category bird
python scripts/mine_hard_negatives.py data/extracted/frames models/production/current --pool bird_confusers

# Hour 8-12: pHash dedup on existing 98K
python scripts/dedup_pipeline.py <legacy_images_root> --out-dir data/dedup --phash-hamming 4

# Hour 12-16: provenance audit
python scripts/audit_provenance.py --raw-dir data/raw --strict

# Hour 16-48: label turret frames + bird FPs, then generate a clean split
python scripts/generate_split.py --manifest data/labeled/manifest.jsonl --out-dir data/splits --version 002
python scripts/dataset_stats.py --manifest data/labeled/manifest.jsonl
```

## Local environment (Mac)

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
# For MPS inference, NMS falls back to CPU — set:
export PYTORCH_ENABLE_MPS_FALLBACK=1
```

Baseline inference on M-series Mac MPS: ~100ms/frame (~10 FPS) at 640px. Production target is ≥60 FPS on Jetson Orin Nano via TensorRT.

## Training

Open `notebooks/rcws_yolo26_v5_pipeline.ipynb` in Colab. All configs are pinned under `configs/`, so a training run is fully reproducible from repo state + data version.

## Promotion

No model ships without **all four gates** (§12):

1. Aggregate (mAP ≥ previous, precision ≥ 0.90, recall ≥ 0.70)
2. Per-class (no regressions on drone/airplane; bird must improve; helicopter ≥ 0.40 once bootstrapped)
3. Slice tests (ground-to-air, bird FP, hard-neg FP, small-object)
4. Operational (manual, Emre runs 30 min on turret — checklist in `configs/promotion_gates.yaml`)

## Versioning

- `data/raw/` is **append-only** — never modify.
- Every training run records: data version, split version, ontology version, git commit.
- Google Drive mirrors `data_versions/` and `models/`.
- Git tracks scripts, configs, notebooks — **not** images or weights.
