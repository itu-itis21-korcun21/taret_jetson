# Jetson Orin Nano — Deployment Readiness

**Status at v0.1:** end-to-end deployment **not yet validated**. This document is the
checklist that must be completed before any model is treated as production on Jetson.

> **Scope reminder.** This is a detection-runtime readiness checklist. It does not cover
> any downstream actuation, engagement, or human-in-the-loop policy.

## 1. Target platform

| Item                    | Target                                              |
|-------------------------|-----------------------------------------------------|
| Device                  | NVIDIA Jetson Orin Nano                             |
| OS                      | JetPack (record exact version on first deploy)      |
| Inference engine        | TensorRT (FP16, INT8 once calibrated)               |
| Frame source            | Turret camera; resolution and FPS recorded per session |
| Inference target        | ≥ 60 FPS at deployment input size                   |
| Model input size        | 640 (iteration) → 1280 (production candidate)       |

## 2. Export pipeline (planned)

```text
Ultralytics .pt
   ↓ ultralytics export, opset frozen
ONNX
   ↓ trtexec / Python TRT API
TensorRT engine (FP16)
   ↓ INT8 calibrator on held-out calibration set
TensorRT engine (INT8)
```

| Stage                  | Status        | Owner       | Notes                                                |
|------------------------|---------------|-------------|------------------------------------------------------|
| `.pt` reproducibility  | implemented   | `<ml-eng>`  | Pinned configs + seeds + data version                |
| ONNX export            | partial       | `<ml-eng>`  | Notebook step exists; spot-check on 50 frames        |
| TRT FP16 engine        | not done      | `<jetson>`  | Run `trtexec --fp16` on Jetson                       |
| TRT INT8 engine        | not done      | `<jetson>`  | Requires representative calibration set (see §4)     |
| Parity test (PyTorch ↔ ONNX ↔ TRT) | not done | `<jetson>`  | Acceptance: |Δprecision| ≤ 0.01, |Δrecall| ≤ 0.01    |

## 3. Performance targets

| Metric                                       | Target           | Measurement method                        |
|----------------------------------------------|------------------|-------------------------------------------|
| End-to-end latency (camera → detection out)  | ≤ 33 ms          | Timestamp at frame ingress and detection emit |
| Sustained throughput                         | ≥ 60 FPS         | 10-minute run, 95th-percentile            |
| Cold-start time                              | ≤ 5 s            | First detection after process launch      |
| Memory footprint                             | record actual    | `tegrastats` for 10 min                   |

## 4. INT8 calibration set

- Source: a stratified sample drawn from `data/splits/val.txt` representative of all four `slices` in `configs/split_policy.yaml` (`ground_to_air`, `bird`, `hard_neg`, `small_object`).
- Size: 500–2000 frames (bound experimentally on Jetson memory).
- Lock the calibration set as `data/calibration/<engine_id>/manifest.jsonl` and treat it as append-only.
- Re-calibrate **every** time the model changes; do not reuse calibration across model versions.

## 5. Acceptance gates for Jetson promotion

- [ ] TRT FP16 engine builds without warnings on the target device
- [ ] TRT INT8 engine passes parity test against PyTorch baseline on the calibration set
- [ ] All four `promotion_gates.yaml` slice tests still pass when scored on TRT outputs
- [ ] Sustained ≥ 60 FPS on a 10-min turret feed
- [ ] Memory and thermal envelope verified via `tegrastats`
- [ ] Cold-start under target
- [ ] Reproducible build script committed (filename, command, exact JetPack/TRT versions)

## 6. Rollback

- `models/production/current` is a symlink. Rollback = re-point the symlink to the prior tag.
- Keep the last 3 promoted engines on disk.
- No silent rollbacks; record in `docs/pipeline_changelog.md`.

## 7. Out of scope

- Camera ISP tuning, mount calibration, ballistics, mechanical envelope, fire-control or actuation.
- Anything in `runtime/` that is not a pure detection inference path is out of scope for this readiness doc.
