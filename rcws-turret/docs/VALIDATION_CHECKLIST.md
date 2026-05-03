# Validation Checklist

Use this for **every** candidate model. Sign and date the bottom. Do not hand-wave.

> Gates 1–3 are auto-checked by `scripts/check_promotion_gates.py`.
> Gate 4 (operational) is human-reviewed; it is **not** an autonomous-engagement test.

## Pre-conditions

- [ ] `git status` clean on a tagged commit
- [ ] `data version` recorded in run metadata
- [ ] `split version` matches `configs/split_policy.yaml:version`
- [ ] `ontology version` matches `configs/ontology_v002.yaml:version`
- [ ] `./rcws audit --raw-dir data/raw --strict` exits 0
- [ ] `./rcws stats --manifest data/labeled/manifest.jsonl` reviewed; class counts plausible

## Gate 1 — Aggregate

| Metric                | Threshold                       | Result   | Pass? |
|-----------------------|---------------------------------|----------|-------|
| mAP@0.5               | ≥ previous_model                |          | [ ]   |
| precision @ conf=0.50 | ≥ 0.90                          |          | [ ]   |
| recall    @ conf=0.50 | ≥ 0.70                          |          | [ ]   |

## Gate 2 — Per-class

| Class       | Rule                                | Current | Candidate | Pass? |
|-------------|-------------------------------------|---------|-----------|-------|
| drone       | no regression > 2 AP                | 0.92    |           | [ ]   |
| bird        | must improve each version           | 0.15    |           | [ ]   |
| airplane    | no regression > 3 AP                | 0.65    |           | [ ]   |
| helicopter  | must exceed 0.40 (if `n ≥ 200`)     | 0.00    |           | [ ]   |

## Gate 3 — Slice tests

| Slice                  | Requirement                                     | Result | Pass? |
|------------------------|-------------------------------------------------|--------|-------|
| `slice_ground_to_air`  | mAP within 5 AP of aggregate                    |        | [ ]   |
| `slice_bird`           | < 0.10 of bird frames misclassified as drone    |        | [ ]   |
| `slice_hard_neg`       | < 5 FPs per 1000 background frames @ conf=0.50  |        | [ ]   |
| `slice_small_object`   | recall > 0.50 for objects < 32px                |        | [ ]   |
| `slice_adverse`        | qualitative review (record outcome)             |        | [ ]   |

## Gate 4 — Operational (human-reviewed, NOT engagement)

> A 30-minute turret-feed evaluation. The reviewer watches detections only and records
> persistence + FP behavior. **No engagement decisions are tied to this gate.**

- [ ] Detection persistence on confirmed targets within 2s of appearance
- [ ] Detection persistence across brief occlusion (re-acquire after gap)
- [ ] Zero FP detections classified as `drone` on bird/cloud test segments (30 min)
- [ ] Inference ≥ 30 FPS on Mac MPS (interim) / ≥ 60 FPS on Jetson (target)
- [ ] ONNX export succeeds; spot-check parity vs PyTorch on 50 frames

## Decision

- [ ] All four gates **pass** → promote (update `models/production/current` symlink, log to `promotion_log.jsonl`)
- [ ] Any gate **fails** → block; file an issue, no override

**Reviewed by:** _______________________  **Date:** ____________
**Model id:** _________________________  **Data version:** ____
