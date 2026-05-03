# TODO / Issues — v0.1 backlog

Mirror of the GitHub issues. Source of truth is GitHub once issues are filed; this file
is a flat list for offline review.

> Format: `[priority] title — owner — acceptance`

## P0 (block production)

- **[P0] Backfill provenance audit on legacy datasets** — `<data-eng>` — every entry in `approved_sources.yaml.current_sources` has non-null `tier` and `audit_status: verified`; quarantined batches recorded in changelog.
- **[P0] Collect turret-camera domain data** — `<lead>` — ≥ 30 min empty sky + ≥ 30 min with test drone in `data/raw/turret_captures/session_*`; manifests pass strict audit.
- **[P0] Bird class rebalance** — `<ml-eng>` — bird labels ≥ 5000 from CC sources; `slice_bird` gate 3 threshold met on candidate model.
- **[P0] Helicopter class bootstrap** — `<ml-eng>` — helicopter labels ≥ 200; gate 2 helicopter rule activates and is met.
- **[P0] Re-baseline mAP on dedup'd, leak-safe splits** — `<lead>` — first clean run logged; `promotion_gates.yaml.aggregate.mAP_50.current_baseline` updated with a non-inflated number.

## P1 (block release)

- **[P1] ONNX → TRT FP16 build on Jetson** — `<jetson>` — engine builds on target device; parity test passes vs PyTorch on 50 frames.
- **[P1] INT8 calibration set + engine** — `<jetson>` — calibration manifest committed; INT8 engine passes parity gate.
- **[P1] Operational gate dry-run** — `<operator>` — 30-min turret evaluation completed; checklist in `VALIDATION_CHECKLIST.md` signed.
- **[P1] Enable `background_confuser` class** — `<ml-eng>` — ≥ 500 confuser labels; class enabled in `data.yaml` (`nc=5`); ontology bumped.
- **[P1] Pipeline unit tests** — `<eng-2>` — pytest skeleton; tests for `dedup_pipeline`, `generate_split` leakage assertions, `audit_provenance` schema.

## P2 (good hygiene)

- **[P2] CLIP-based semantic dedup** — `<lead>` — optional stage-2 in `dedup_pipeline.py`; documented as opt-in in USAGE.
- **[P2] Automated `slice_report.json` generation** — `<lead>` — script that derives slices from labels + tags, no hand assembly.
- **[P2] DVC evaluation for `data/raw/`** — `<data-eng>` — decision recorded; adopt or reject with rationale.
- **[P2] PR template enforcing "which gate(s) does this affect"** — `<lead>` — `.github/pull_request_template.md`.
- **[P2] Active-learning cycle log** — `<ml-eng>` — `active_learning/cycle_log.jsonl` populated automatically per cycle.
