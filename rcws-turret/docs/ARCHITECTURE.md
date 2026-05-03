# Architecture (text)

```
                         ┌──────────────────────────────────────┐
                         │           DATA INGEST                │
                         │                                      │
  CC video / proprietary │  download_cc_videos.py               │
  / turret captures      │  extract_frames.py (1 fps + SSIM)    │
                         │  make_source_manifest.py             │
                         └────────────────┬─────────────────────┘
                                          │  data/raw/<source>/<batch>/
                                          ▼
                         ┌──────────────────────────────────────┐
                         │         PROVENANCE GATE              │
                         │  audit_provenance.py --strict        │
                         │  • per-batch manifest schema         │
                         │  • approved_sources.yaml tier check  │
                         │  • T5 cannot be used for training    │
                         └────────────────┬─────────────────────┘
                                          ▼
                         ┌──────────────────────────────────────┐
                         │       DEDUP + CLUSTER                │
                         │  dedup_pipeline.py (pHash + opt CLIP)│
                         │  → kept_manifest.jsonl (cluster_id)  │
                         └────────────────┬─────────────────────┘
                                          ▼
                         ┌──────────────────────────────────────┐
                         │       LABELING + AL LOOP             │
                         │  labeling_guide.md (ontology v002)   │
                         │  compute_priority.py (AL scoring)    │
                         │  active_loop.py (session manager)    │
                         │  mine_hard_negatives.py (FP bank)    │
                         └────────────────┬─────────────────────┘
                                          │  data/labeled/manifest.jsonl
                                          ▼
                         ┌──────────────────────────────────────┐
                         │       LEAK-SAFE SPLIT                │
                         │  generate_split.py                   │
                         │  • group: source → video_id → cluster│
                         │  • stratify by class                 │
                         └────────────────┬─────────────────────┘
                                          ▼
                         ┌──────────────────────────────────────┐
                         │       TRAINING                       │
                         │  notebooks/rcws_yolo26_v5_pipeline   │
                         │  training_config.yaml (yolo26s)      │
                         └────────────────┬─────────────────────┘
                                          │  models/experiments/<exp>/best.pt
                                          ▼
                         ┌──────────────────────────────────────┐
                         │       EVAL + GATES                   │
                         │  eval_metrics.py (mAP / P/R/F1)      │
                         │  → metrics.json                      │
                         │  check_promotion_gates.py            │
                         │  • Gate 1 aggregate                  │
                         │  • Gate 2 per-class                  │
                         │  • Gate 3 slice (small/bird/hardneg) │
                         │  • Gate 4 human review (no autonomy) │
                         └────────────────┬─────────────────────┘
                                          ▼ (only if all 4 PASS)
                         ┌──────────────────────────────────────┐
                         │       PROMOTE + EXPORT               │
                         │  models/production/current symlink   │
                         │  export_onnx.py (.pt → ONNX + parity)│
                         │  Jetson: ONNX → TensorRT FP16/INT8   │
                         └────────────────┬─────────────────────┘
                                          ▼
                         ┌──────────────────────────────────────┐
                         │       INFERENCE (boundary)           │
                         │  detect_inference.py                 │
                         │  → detections.jsonl (schema v0.1)    │
                         └────────────────┬─────────────────────┘
                                          │
        ▲ ── perception scope ends here ──┴── perception scope ends here ── ▲
                                          │
                                          ▼
                         ┌──────────────────────────────────────┐
                         │       CONSUMERS (out-of-repo)        │
                         │  Logging  Monitoring  Review UI      │
                         │  (read-only, see CONSUMER_API.md)    │
                         └──────────────────────────────────────┘
```

## Boundary

The horizontal line above marks the perception/runtime boundary.

- **Above the line** is fully owned by this repository: ingest → train →
  evaluate → export → inference. Output is a JSONL file conforming to the
  schema in `docs/JSON_SCHEMA.md`.
- **Below the line** is a separate concern. Consumers (logging stores,
  monitoring dashboards, manual review UIs) read the JSONL contract
  read-only. No code in `runtime/` or any external system is part of the
  v0.1 perception release.

## Auxiliary tooling

```
scripts/visualize_detections.py     overlay PNG/MP4 (review only)
scripts/build_unified_manifest.py   merge multiple sources → manifest.jsonl
scripts/dataset_stats.py            per-class + per-source distribution
tests/                              pytest: split leakage, dedup, audit, eval
```

## Determinism + provenance

Every artifact downstream of training records:

- `data version` (split + manifest hash)
- `ontology version`
- `model_sha256`
- git commit (when the repo is initialised as git)

This makes any detection record traceable back to a specific training run +
data slice.
