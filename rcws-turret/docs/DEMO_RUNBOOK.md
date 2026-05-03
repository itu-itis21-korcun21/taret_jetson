# Demo Runbook — rcws-turret v0.1

Audience: internal team and stakeholders.
Goal: 15–25 minute demo that shows discipline, not a fancy model.

> **Demo scope:** detection pipeline + dataset hygiene + promotion gates.
> Do **not** demo any engagement, lock-on UI, or fire-control behavior. If a viewer asks,
> say plainly: "Out of scope for this pipeline. We only ship a detection model and the
> evidence that it meets gates."

## 0. Pre-flight (do this 30 min before the demo)

```bash
cd rcws-turret
source .venv/bin/activate
export PYTORCH_ENABLE_MPS_FALLBACK=1
./rcws --help                                          # sanity-check CLI
./rcws audit --raw-dir data/raw                        # should print clean or flagged batches
./rcws stats --manifest data/labeled/manifest.jsonl    # current dataset shape
ls models/production/                                   # confirm a current model exists
```

If any of the above fail, **abort the demo** and fix first. Do not improvise.

## 1. Demo flow (15–25 min)

### Act 1 — "What was wrong" (3 min)
- Open `README_final.md` "What this repo solves" table.
- Pick **two** rows to dwell on: bird FPs and split leakage. These are the easiest to grasp.

### Act 2 — "How we made data trustworthy" (6 min)

**(a) Provenance audit — 90s.**
```bash
./rcws audit --raw-dir data/raw --strict
```
- Show that any unmanifested batch is rejected.
- Open one `source_manifest.json` and walk through `tier`, `license_type`, `verified_by`.

**(b) Dedup — 90s.**
```bash
./rcws dedup data/extracted/frames --out-dir data/dedup/demo_run --phash-hamming 4
```
- Highlight `kept_manifest.jsonl`. Explain why frame-level dedup is required before split.

**(c) Leak-safe split — 90s.**
```bash
./rcws split --manifest data/labeled/manifest.jsonl --out-dir data/splits --version 002
```
- Open `configs/split_policy.yaml`; explain `video_id` and `dedup_cluster_id` grouping.

**(d) Hard-negative mining — 90s.**
```bash
./rcws mine-hn data/extracted/frames models/production/current --pool bird_confusers
```
- Show that **every** detection on a known-negative source is, by definition, a false positive.

### Act 3 — "How we decide a model can ship" (6 min)

**(a) Open `configs/promotion_gates.yaml`.** Walk through gates 1–4 in 60s each.

**(b) Run the auto-checker.**
```bash
./rcws gates --metrics <m.json> --slices <s.json>
```
- Demo on a candidate that **fails** at least one slice. Failure is the point.
- Then demo on one that passes.

**(c) Explain gate 4 (operational).** State: "30-minute human-reviewed turret evaluation. No autonomous engagement. We measure detection persistence and FP rate."

### Act 4 — "What's left" (3 min)
- Open `TODO_ISSUES.md`. Walk through the P0 items.
- Open `docs/RISK_REGISTER.md`. Pick the top 3 risks; state the mitigation.

### Act 5 — Q&A (5 min)

## 2. Honest risks to mention (proactively, before being asked)

| Risk to disclose                                     | Honest framing                                                                                  |
|------------------------------------------------------|------------------------------------------------------------------------------------------------|
| Current 0.877 mAP is inflated                        | Pre-dedup, pre-leak-safe split. Re-baseline on first clean run.                                 |
| Helicopter class is empty                            | Gate 2 will block until ≥200 labels; flagged in `promotion_gates.yaml` (`activates_when`).      |
| Legacy data licenses unverified                      | `audit_status: pending` for most legacy sources in `approved_sources.yaml`. Treat as research.  |
| Jetson end-to-end not yet validated                  | Targeting ≥60 FPS via TensorRT; current Mac MPS ~10 FPS at 640px. See `JETSON_DEPLOYMENT_READINESS.md`. |
| No unit tests on pipeline scripts                    | Mitigated by manifest validation + audit; will add in v0.2.                                     |

## 3. What NOT to do during the demo

- Do not show the `runtime/` folder or anything described as lock/track UI. **Out of scope.**
- Do not claim a number you have not just produced live or can point to in a config.
- Do not skip a failed audit or a failed gate "just to keep the demo going". The point is that the gates **block**.
