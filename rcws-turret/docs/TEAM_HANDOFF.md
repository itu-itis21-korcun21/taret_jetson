# Team Handoff — rcws-turret v0.1

## 1. Purpose

Establish ownership, contracts, and the cadence for working in this repo. This document
is the source of truth for who owns what; if a name conflicts with another doc, this one wins.

## 2. Roles & ownership

> **Owner placeholders** — replace with real names. `<lead>` = ML/pipeline lead.

| Area                               | Owner       | Backup      | Decision rights                          |
|------------------------------------|-------------|-------------|------------------------------------------|
| Pipeline code (`scripts/`, `rcws`) | `<lead>`    | `<eng-2>`   | Schema and CLI changes                   |
| Configs (`configs/`)               | `<lead>`    | `<eng-2>`   | Ontology, gates, split policy            |
| Dataset governance                 | `<data-eng>`| `<lead>`    | Source approval, license verification    |
| Labeling QA                        | `<labeler>` | `<lead>`    | Edge-case calls, re-annotation routing   |
| Training runs                      | `<ml-eng>`  | `<lead>`    | Hyperparams within `training_config.yaml`|
| Promotion decision                 | `<lead>`    | n/a         | Final yes/no on production symlink       |
| Operational gate (human-reviewed)  | `<operator>`| `<lead>`    | Pass/fail on turret evaluation           |
| Jetson deployment                  | `<jetson>`  | `<ml-eng>`  | TRT export, runtime perf                 |

## 3. Repo contracts

These are non-negotiable; PRs that violate them must be rejected.

- **Append-only `data/raw/`.** No edits, no deletions. Bad batches get quarantined under a new path.
- **Per-batch manifest.** Every `data/raw/<source>/<batch>/` MUST contain `source_manifest.json` (see `scripts/make_source_manifest.py`). Audited by `audit_provenance.py --strict`.
- **Splits regenerated, never edited.** Always re-run `generate_split.py`. Never hand-edit `splits/*.txt`.
- **Promotion via gates only.** No symlink update without `check_promotion_gates.py` exit 0 + signed operational checklist.
- **Configs are versioned.** Bumping ontology or gates requires a new `version:` field and a `pipeline_changelog.md` entry.

## 4. Working agreements

| Agreement                                                                | Rationale                                       |
|--------------------------------------------------------------------------|-------------------------------------------------|
| New training experiment lives in `models/experiments/<exp_id>/`          | Keeps `production/` clean and rollback-safe     |
| Every PR cites the gate(s) it affects                                    | Forces reviewer to think about regressions      |
| Bird vs drone ambiguous label → flag, do not guess                       | Bird FPs are the #1 known failure mode          |
| Twitter/X / Telegram ingestion → blocked at audit; legal review required | License risk, see `approved_sources.yaml`       |
| Operational gate failure → block, do not override                        | Detection in deployment domain is the real test |

## 5. Cadence

- **Daily standup async**: ingestion stats + open gate failures.
- **Weekly**: data version freeze, candidate promotion review.
- **Per training run**: post-mortem entry in `docs/pipeline_changelog.md`.

## 6. Out of scope for this team and this repo

The following are **not** owned by this repo or this handoff:
- Engagement / fire-control logic
- Target prioritization or aim cueing
- Autonomous decision to act on a detection
- Hardware actuation, ballistics, or weapon-side software

These belong to a separate system that consumes (or does not consume) this detection
pipeline's output, gated by human-in-the-loop policies defined elsewhere. **No artifact
in this repo should be interpreted as a fire-control component.**

## 7. Onboarding (new teammate, day-1 to day-3)

| Day | Action                                                                                  |
|-----|-----------------------------------------------------------------------------------------|
| 1   | Read `README_final.md`, `docs/RCWS_ML_Pipeline_v2.md`, this file.                       |
| 1   | Run `./rcws --help`, `./rcws audit`, `./rcws stats` against a sample manifest.          |
| 2   | Walk through `notebooks/rcws_yolo26_v5_pipeline.ipynb` end-to-end on a small subset.    |
| 2   | Label 50 frames using `configs/labeling_guide.md`; QA with `<labeler>`.                 |
| 3   | Shadow a promotion-gate run (`./rcws gates …`) on a candidate model.                    |
