# `runtime/` — scope policy

This directory holds operational runtime code that is **outside the v0.1
detection-pipeline release**. It is not part of the artifacts described in
`README_final.md`, `docs/TEAM_HANDOFF.md`, or `docs/RELEASE_NOTES_v0.1.md`.

## What v0.1 covers (in this repo)

- Dataset ingestion, dedup, provenance, splits — `scripts/`
- Training pipeline + configs — `notebooks/`, `configs/`
- Promotion gates 1–3 (auto) and gate 4 (human-reviewed detection evaluation)
- ONNX export + parity check — `scripts/export_onnx.py`
- Clean detection-inference adapter — `scripts/detect_inference.py`

The detection-pipeline output contract is: **a JSON list of bounding boxes
with class id, confidence score, and source frame metadata.** That is the
boundary at which v0.1 ends.

## What `runtime/` does

Anything downstream of the detection adapter — including target tracking
("lock-on"), target selection, target switching, persistence across occlusion,
or any operator-facing UI for engagement decisions — lives here. **These
behaviors are not designed, modified, evaluated, or documented as part of
v0.1.** Promotion gate 4 in `configs/promotion_gates.yaml` is a 30-minute
**human-reviewed detection evaluation** on a turret feed (detection
persistence + FP rate). It is not an autonomous-engagement test, and it is
not gated by any code in this directory.

## Owner

| Item                        | Owner       |
|-----------------------------|-------------|
| Files in `runtime/`         | `<runtime-owner>`  *(replace with real name)* |
| Detection contract producer | `<lead>` (via `scripts/detect_inference.py`) |

## Connecting a new model

To consume a newly promoted detection model from this repo, **do not modify
the v0.1 detection scripts**. Instead, point `runtime/` code at the stable
output contract produced by `scripts/detect_inference.py`:

```bash
./.venv/bin/python scripts/detect_inference.py \
  --model models/production/current \
  --source <frame_or_video> \
  --out detections.jsonl
```

The output is one JSON object per frame:

```json
{"frame_path": "...", "detections": [{"xyxy": [...], "score": 0.83, "cls": 0}]}
```

`runtime/` code reads this contract; the v0.1 release does not depend on
anything inside `runtime/`.

## Out of scope for v0.1 review

Code inside this directory is **not** subject to the v0.1 validation
checklist (`docs/VALIDATION_CHECKLIST.md`), the v0.1 risk register
(`docs/RISK_REGISTER.md`), or the Jetson readiness checklist
(`docs/JETSON_DEPLOYMENT_READINESS.md`). It has its own owner and its own
review process, defined elsewhere by the runtime team.
