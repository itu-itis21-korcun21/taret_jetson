# Pipeline changelog

## v002 — 2026-04-19 (initial pipeline scaffold)

Built from `RCWS_ML_Pipeline_v2.md`. Replaces the single Colab notebook approach with a disciplined repo layout.

### Added
- `configs/data.yaml`, `ontology_v002.yaml`, `approved_sources.yaml`, `split_policy.yaml`, `promotion_gates.yaml`, `training_config.yaml`, `labeling_guide.md`
- 9 pipeline scripts (see `README.md`)
- `notebooks/rcws_yolo26_v5_pipeline.ipynb` — end-to-end training pipeline
- Folder structure: `data/{raw,extracted,dedup,labeled,splits}`, `models/{production,experiments}`, `active_learning/`, `hard_negatives/`

### Policy changes vs v001 training notebook
- **Splits** now group by `video_id` and `cluster_id` — no more frame-level splits that leak near-duplicates
- **CONF_THRS** target moved from 0.28 (recall-first) to calibrated-per-model targeting precision ≥ 0.95 (Gate 1)
- **Training start** from pretrained `yolo26s.pt`, not previous best — avoids catastrophic forgetting on class rebalancing
- **Social media ingestion** restricted to YouTube CC + Pexels/Pixabay; Twitter/X and Telegram disabled pending legal review
- **Promotion** requires 4 gates (aggregate, per-class, slice, operational); old process was "eyeball mAP and ship"

### Known gaps to close before v5 release
- Helicopter class has 0 labels — bootstrap needed (Action #6)
- Bird class has 89 labels in legacy set; need 5000+ from CC sources (Action #2)
- Turret-camera domain data not yet collected (Action #1, #5)
- Source provenance audit not yet run on legacy datasets (Action #4)
- `background_confuser` class disabled until ≥ 500 labels exist (Action #7)

### Next version targets (v003)
- CLIP-based slice_report.json generation (automate slice assembly)
- Track retrain triggers automatically in `active_learning/cycle_log.jsonl`
- Optional: DVC for data versioning if dataset grows past 500K images
