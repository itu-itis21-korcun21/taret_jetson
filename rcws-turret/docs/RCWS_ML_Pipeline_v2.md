# ALBATRON DYNAMICS — RCWS ML Pipeline v2
## Counter-UAS Detection: Dataset → Deployment Pipeline
### Tailored to: YOLO26s · Jetson Orin Nano · 4-Class · Ground-to-Air

---

## EXECUTIVE PLAN (10 bullets)

1. **Your dataset is 96.2% drone, 0.1% bird, 3.7% airplane, 0% helicopter — this isn't imbalance, it's a single-class detector pretending to be multi-class.** Your 0.877 mAP is almost entirely drone AP. Bird and helicopter performance in the field is near-zero. Fix class distribution before anything else.

2. **Domain mismatch is your #1 silent killer.** Your training data is predominantly top-down aerial view (Maciullo, VisDrone), but your RCWS turret looks UP at the sky. Every frame from your turret camera is out-of-distribution for your current model. You need ground-to-air collection urgently.

3. **Your 89 bird annotations vs 132,160 drone annotations means the model has learned "if it moves in the sky, it's a drone."** In real deployment, birds will flood your FP rate. You need 5,000+ bird annotations from ground-to-air viewpoint minimum.

4. **Social media video harvesting (Twitter/X, Telegram) is your cheapest data source but has legal and quality landmines.** Each platform has different ToS for ML training. Build a provenance pipeline that captures license, URL, download date, and content hash BEFORE any frame enters training.

5. **Your Colab notebook has no dedup, no session-level split, and no provenance tracking.** The 98K images likely contain 30-40% near-duplicates from video extraction, meaning your 0.877 mAP is inflated. Real-world performance is probably 0.75-0.80.

6. **Active learning on your turret camera footage is the highest-ROI activity.** Run inference on every real-world test video, collect FPs and low-confidence frames, label them, retrain. This single loop will do more than adding another 50K internet images.

7. **Hard-negative mining with bird footage is mission-critical for RCWS.** A false positive on a bird → turret tracks a bird → wasted response time or worse. Download CC-licensed bird flight videos, run your model, every detection is an FP to add.

8. **You're training on Colab T4 with batch 32 at 640px.** This is fine for iteration but leaves performance on the table. Before final deployment, do one run at IMG_SIZE=1280 on a better GPU — your small-drone recall will jump significantly.

9. **Your CONF_THRS=0.28 is too low for production.** At 0.28, you're trading precision for recall. For a weapon system, precision must dominate. Calibrate threshold on a proper val set — target 0.95+ precision even if recall drops to 0.70.

10. **Event-driven retraining, not scheduled.** Retrain when: (a) >500 new labeled frames from turret footage, (b) FP rate on field tests exceeds baseline +10%, (c) new class added (helicopter), (d) new deployment environment (night, rain, different geography).

---

## IMPLEMENTATION BLUEPRINT

---

### 1. Dataset Failure Analysis (Your Specific Data)

**Current state — what's actually broken:**

| Issue | Severity | Evidence | Impact |
|---|---|---|---|
| Bird class: 89 labels (0.1%) | **CRITICAL** | Training notebook shows 89 bird instances | Model cannot distinguish bird from drone — catastrophic for RCWS |
| Helicopter class: 0 labels | **CRITICAL** | Explicitly 0 in your data.yaml | Model will classify helicopters as drones or miss entirely |
| Domain mismatch: top-down vs ground-to-air | **CRITICAL** | Maciullo (56K, your largest source) is aerial-view drone imagery | Turret camera sees sky background + bottom of drones — completely different distribution |
| No dedup before split | **HIGH** | Notebook splits after merge, no hash/embedding dedup | Train/val/test leak from same-video frames → mAP inflated 5-15% |
| No provenance tracking | **HIGH** | ZIP downloads from Drive, no manifest | Cannot audit which images came from where — legal risk |
| Maciullo dominance (57% of dataset) | **MEDIUM** | 56,821 of 98,739 images | Model overfit to Maciullo's capture conditions |
| Hard negatives only ~2K | **MEDIUM** | COCO outdoor scenes | Insufficient for production FP rate |
| No night/dusk/rain data | **MEDIUM** | All sources are daytime clear sky | Complete failure in adverse conditions |
| NAbirds merge uncertain | **LOW** | Notebook notes "merge kontrolü lazım" | Possible mislabeled data contamination |

**Required diagnostic actions:**

```
1. Run model on 500 frames of YOUR turret camera footage
   → Measure precision/recall on ground-to-air domain
   → This will likely show mAP drop of 15-25% vs Colab eval

2. Run model on 2 hours of bird flight footage (YouTube CC)
   → Count FPs — every bird detected as drone is a critical FP
   → This establishes your bird-FP baseline

3. Compute pHash for all 98,739 images
   → Count clusters with Hamming distance ≤ 4
   → Expected: 25,000-35,000 near-duplicates

4. Per-class AP breakdown (not just aggregate mAP):
   → drone AP: probably ~0.92
   → airplane AP: probably ~0.60-0.70
   → bird AP: probably ~0.10-0.30 (meaningless with 89 samples)
   → helicopter AP: 0.00 (no data)
```

---

### 2. Approved-Source Policy

**Your context: savunma/defence startup building a weapon station. Provenance matters both for SSB compliance and legal exposure.**

| Tier | Source | Examples for RCWS | License Requirement | Use |
|---|---|---|---|---|
| **T1 — Owned** | Your turret camera, your test flights | Turret webcam recordings, Albatron test drones | Full ownership | Train + Deploy |
| **T2 — Licensed** | Commercial datasets, government data | xView, DOTA (check commercial clause) | Written license on file | Train + Deploy |
| **T3 — CC-Licensed** | CC-BY, CC-BY-SA, CC0, public domain | Flickr CC bird photos, Wikimedia, NASA | License verified per-item | Train + Deploy |
| **T4 — Social Media (restricted)** | Twitter/X, Telegram, YouTube | Drone flight videos, bird footage | **Platform-specific — see below** | Train only after compliance check |
| **T5 — Academic** | Non-commercial research datasets | VisioDECT (IEEE DataPort) | Cannot use for production | Eval/benchmark only |

**Social media platform rules:**

| Platform | ML Training Allowed? | Constraint | Collection Method |
|---|---|---|---|
| **YouTube** | CC-licensed videos ONLY | Non-CC videos prohibited for training. Must check per-video license | yt-dlp with `--match-filter "license=Creative Commons"` |
| **Twitter/X** | Restricted since 2023 | ToS §4 prohibits scraping for ML. Enterprise API has data licensing agreements | Must use official API with commercial data license OR use only CC-posted content with proof |
| **Telegram** | No blanket permission | Public channels have no standard license. Content ownership remains with poster | Contact channel owners for written permission per-batch |
| **Flickr** | CC-filtered search | Filter by CC-BY, CC-BY-SA, CC0 only | Flickr API with license filter |
| **Pexels/Pixabay** | Yes (free commercial) | License allows ML training | Direct download, save license URL |

**CRITICAL WARNING:** "Sosyal medyadan besleme" is high-risk without proper licensing. For a savunma projesi, one improperly licensed training image can block SSB approval. Recommendation: start with T1 (own footage) + T3 (CC-licensed) only. Add T4 social media sources only after establishing a legal review process.

**Provenance manifest (required for every batch):**

```json
{
  "batch_id": "ALBATRON-2026-004",
  "source_tier": "T3",
  "source_platform": "youtube",
  "source_urls": ["https://youtube.com/watch?v=..."],
  "license_type": "CC-BY-4.0",
  "license_verified_by": "emre",
  "download_date": "2026-04-16",
  "content_hash_sha256": "a1b2c3...",
  "frame_extraction_method": "1fps_ssim_filtered",
  "total_frames_extracted": 342,
  "approved_for": "training",
  "notes": "Bird flight footage, ground-to-air, daytime"
}
```

---

### 3. Collection Workflow — Targeted to Your Gaps

**Priority gap matrix (ordered by deployment risk):**

| Gap | Risk if Unfixed | Cheapest Source | Frames Needed | Effort |
|---|---|---|---|---|
| Bird ground-to-air footage | FPs on every bird = unusable system | YouTube CC bird flight videos + Pexels | 5,000+ labeled bird frames | 1 week |
| Own turret camera footage | Model fails on actual deployment view | Record with your webcam + test drones | 2,000+ frames | 3 days |
| Helicopter footage | Misclassification as drone | YouTube CC helicopter videos + Flickr | 1,000+ labeled frames | 5 days |
| Night/dusk conditions | Complete failure after dark | Record own footage at dusk + CC sources | 1,000+ frames | 1 week |
| Hard negatives (sky, buildings, trees from ground-up) | FPs on clouds, antennas, kites | Record empty sky from turret + Pexels sky images | 3,000+ frames | 3 days |
| Small drone at distance (>100m) | Miss detection at useful range | Own test flights at varying distances | 500+ frames | 2 days |

**Social media collection pipeline (if you proceed with T4 sources):**

```
Step 1: Search keywords
  YouTube CC: "drone flying footage" "bird in flight" "helicopter takeoff"
              "kuş uçuşu" "drone test flight" "helikopter kalkış"
  Telegram:   Join drone/aviation channels → contact admin for permission
  Twitter/X:  DO NOT scrape. Use only embedded CC-licensed media.

Step 2: Per-video compliance check
  □ License type confirmed (CC-BY minimum)
  □ No identifiable persons in footage
  □ No military/restricted content
  □ URL + license + date recorded in manifest

Step 3: Download + hash
  yt-dlp --write-info-json --write-thumbnail -o "batch_%(id)s/%(id)s.%(ext)s"
  sha256sum on downloaded file → record in manifest

Step 4: Frame extraction (see §4)

Step 5: Quarantine review
  New batch sits in quarantine/ for 48 hours
  Random 10% sample reviewed for quality + label feasibility
  Approved → moves to labeled/incoming/
```

---

### 4. Video-to-Frame Extraction Strategy

**Your specific problem: Maciullo dataset (56K images) was likely extracted at high FPS from video, creating massive redundancy.**

| Parameter | Value | Why (for RCWS) |
|---|---|---|
| Base extraction rate | 1 fps | Drones move slowly relative to frame rate — 1fps captures all meaningful poses |
| SSIM threshold | Drop if SSIM > 0.92 between consecutive frames | Hovering drone = near-identical frames = waste |
| Object-motion trigger | Extract extra frames when bbox center moves > 30px between frames | Captures fast-crossing events |
| Temporal group tag | All frames from same video → same `video_id` | **Mandatory for split integrity** |
| Max frames per video | 100 (drone video), 50 (bird video), 30 (helicopter) | Prevent single source from dominating |
| Resolution filter | Drop if longest side < 416px | Below useful detection resolution for 640px training |
| Ground-to-air priority | 2× extraction rate for upward-looking cameras | This is YOUR deployment angle — oversample it |

**Implementation (Python script):**

```python
# extract_frames.py — core logic
import cv2
from skimage.metrics import structural_similarity as ssim

def extract_keyframes(video_path, output_dir, max_frames=100):
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    sample_interval = max(1, int(fps))  # 1 fps
    
    prev_gray = None
    frame_count = 0
    extracted = 0
    
    while cap.isOpened() and extracted < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_count % sample_interval != 0:
            frame_count += 1
            continue
        
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray_resized = cv2.resize(gray, (320, 240))
        
        if prev_gray is not None:
            score = ssim(prev_gray, gray_resized)
            if score > 0.92:  # too similar, skip
                frame_count += 1
                continue
        
        prev_gray = gray_resized
        cv2.imwrite(f"{output_dir}/frame_{extracted:06d}.jpg", frame)
        extracted += 1
        frame_count += 1
    
    cap.release()
    return extracted
```

---

### 5. Dedup + Near-Duplicate Filtering

**Why this is urgent for your dataset:** Your 98,739 images came from 10+ sources, many from video. Without dedup, you likely have 25-35K redundant frames inflating metrics.

**Two-stage pipeline:**

```
Stage 1 — pHash (fast, CPU-only):
  Compute 64-bit perceptual hash per image
  Group by Hamming distance ≤ 4
  Keep highest-resolution image from each group
  Expected removal: 20-30% of dataset

Stage 2 — CLIP embedding (semantic dedup):
  Extract CLIP ViT-B/16 embeddings (runs on Colab T4)
  FAISS index, cosine similarity > 0.92 = near-duplicate
  Within cluster: keep most diverse image (different background/angle)
  Tag all cluster members with same cluster_id for split integrity

Stage 3 — Cross-source dedup:
  Specifically check Maciullo vs Mendeley overlap
  Specifically check Kaggle vs NAbirds overlap
  Remove exact matches across sources
```

**Post-dedup expected dataset size: ~55,000-65,000 unique images.** Your metrics will drop 3-8% but will be HONEST metrics.

---

### 6. Labeling Ontology (RCWS-Specific)

**Your current classes: [drone, bird, airplane, helicopter] — this is a good start but needs refinement.**

```
rcws_target (root)
├── [0] drone
│   ├── multirotor         (quadcopter, hexacopter — most common threat)
│   ├── fixed_wing_uav     (wing-type drones)
│   └── small_drone        (mini/micro, < 250g class)
├── [1] bird               (CRITICAL — your main FP source)
├── [2] airplane
│   ├── commercial         (large, high altitude — low threat)
│   └── general_aviation   (small prop planes — medium relevance)
├── [3] helicopter
└── [4] background_confuser (NEW — essential for FP reduction)
    ├── kite
    ├── balloon
    ├── cloud_artifact
    ├── antenna_tower
    └── lens_flare
```

**Recommendation for v2 training:** Keep 4 classes for now (drone, bird, airplane, helicopter) but ADD class [4] background_confuser. This single addition will cut FPs dramatically.

**For v3+:** Split drone subtypes only when you have >500 instances per subtype and a tactical need to differentiate them.

**Edge-case rules:**

| Scenario | Rule |
|---|---|
| Object < 8px longest side | Label as drone/bird if identifiable; else skip (don't guess) |
| Bird carrying something (looks like drone) | Label as bird — annotator must zoom in |
| Drone with spinning props (motion blur) | Label as drone — blurred props are realistic deployment condition |
| Object partially behind cloud | Label if >30% visible and identifiable |
| Multiple overlapping objects | Separate bounding boxes; flag for QA review |
| Swarm of drones | Each drone gets its own box |
| Ground-level objects | **Exclude** — RCWS monitors airspace, not ground |

---

### 7. QA Rubric

**Gate 1 — Automated (runs on every batch):**

| Check | Threshold | Action |
|---|---|---|
| Bbox area | < 4px² or > 80% of image | Auto-reject |
| Aspect ratio | > 15:1 | Auto-reject (accidental drag) |
| Class distribution per batch | Any class > 90% of batch | Flag — possible lazy labeling |
| Empty labels on object-containing image | 0 labels where model detects objects at conf > 0.7 | Route to re-annotation |
| Bbox overlaps | Same-class IoU > 0.80 | Auto-merge |

**Gate 2 — Cross-annotator agreement (15% double-labeled):**

| Metric | Target | Action if Below |
|---|---|---|
| Cohen's kappa (drone) | κ > 0.85 | Acceptable — drone is well-defined |
| Cohen's kappa (bird) | κ > 0.75 | Retrain annotators on bird edge cases |
| Cohen's kappa (airplane) | κ > 0.80 | Review size/distance ambiguity rules |
| Cohen's kappa (helicopter) | κ > 0.75 | Expected lower — rare class, update guide |

**Gate 3 — Expert review (5% weekly, Emre reviews):**

Focus areas: bird vs drone confusion cases, all background_confuser labels, all objects < 16px, all flagged images.

**With your 4-person team:** Emre = expert reviewer + final QA. If you add annotators (freelance on Roboflow or CVAT), enforce Gate 2 before accepting any batch.

---

### 8. Train/Val/Test Split Rules

**Your current problem: Your notebook splits at image level after merging all sources. This virtually guarantees leakage from video-extracted frames.**

**New split rules:**

```
Split hierarchy:
  1. Split by source_dataset first (ensures source diversity in all splits)
  2. Within each source, split by video_id (all frames from one video → same split)
  3. If no video_id, split by dedup_cluster_id
  4. Stratify to ensure each split has adequate class representation

Target ratios: 70% train / 15% val / 15% test (by video/session count)
```

**Held-out test slices (tagged inside test set):**

| Slice | Contents | Why |
|---|---|---|
| `slice_ground_to_air` | All turret camera footage | YOUR deployment domain |
| `slice_bird` | All bird-containing images | Critical FP measurement |
| `slice_hard_neg` | Background-only images | FP rate measurement |
| `slice_small_object` | Objects < 32px | Detection at range |
| `slice_adverse` | Night, dusk, rain, haze | Operational conditions |

**Model promotion gate: must pass ALL slices, not just aggregate mAP.**

---

### 9. Hard-Negative Mining Plan

**Why this is your fastest win:** Your model at CONF_THRS=0.28 is likely firing on clouds, antennas, and birds constantly. Injecting hard negatives is the fastest path to precision improvement.

**Pipeline:**

```
Phase 1 — Immediate (this week):
  Record 30 min of empty sky from your turret camera
  → Run model → every detection is an FP → label as background_confuser
  → Expected: 200-500 hard negatives from 30 min of footage

Phase 2 — Bird hard negatives (next week):
  Download 20 CC-licensed bird flight videos from YouTube/Pexels
  → Extract frames (1fps) → Run model
  → Every "drone" detection on a bird = critical hard negative
  → Expected: 1,000-3,000 bird frames, many classified as drone

Phase 3 — Environmental hard negatives:
  Record footage in challenging conditions:
  - Cloudy sky (cloud edges trigger detections)
  - Near buildings (antennas, satellite dishes)
  - Trees with movement (wind → moving branches)
  - Sunset/sunrise (lens flare, silhouettes)
  → Run model on each → collect FPs

Phase 4 — Continuous mining:
  Every field test session → run model on full recording
  → All FPs automatically routed to hard_negative pool
  → Reviewed weekly, added to training data
```

**Training integration:**

```python
# In your dataloader, oversample hard negatives:
# Add hard_neg images with 2x sampling weight
# Cap at 15% of total training batch
# This forces the model to see confusing backgrounds more often
```

---

### 10. Active-Learning Loop

**Architecture tailored to your Colab + turret setup:**

```
┌─────────────────────┐
│  Turret Camera       │──── Record all test sessions
│  (webcam)            │     (even when not deploying)
└──────────┬──────────┘
           │ video files
           ▼
┌─────────────────────┐
│  Frame Extraction    │──── 1fps + SSIM filter
│  (local Mac)         │
└──────────┬──────────┘
           │ frames
           ▼
┌─────────────────────┐
│  Model Inference     │──── Run yolo26s_drone_v3_BEST.pt
│  (local Mac MPS)     │     on all extracted frames
└──────────┬──────────┘
           │ detections + confidence scores
           ▼
┌─────────────────────┐     ┌─────────────────────┐
│  Priority Scoring    │────▶│  Human Review Queue  │
│                      │     │  (Roboflow/CVAT)     │
│  Sort by:            │     └──────────┬──────────┘
│  1. Low confidence   │                │
│     (0.28-0.50)      │     ┌──────────▼──────────┐
│  2. FP candidates    │     │  Label Decisions:    │
│     (detect in empty │     │  ✓ Confirmed TP →    │
│      sky region)     │     │    training pool     │
│  3. Bird predictions │     │  ✗ Confirmed FP →    │
│     (high confusion) │     │    hard_neg pool     │
│  4. New environment  │     │  ? Corrected label → │
│     (OOD score)      │     │    training pool     │
└─────────────────────┘     └──────────┬──────────┘
                                       │ >500 new labels
                                       ▼
                            ┌─────────────────────┐
                            │  Retrain on Colab    │
                            │  (event-triggered)   │
                            └─────────────────────┘
```

**Scoring function:**

```python
def compute_priority(detection):
    """Higher score = review first"""
    score = 0.0
    
    # Uncertainty: model isn't sure
    uncertainty = 1.0 - detection.confidence
    score += 0.30 * uncertainty
    
    # FP suspect: detection in known-empty region or background-heavy image
    if detection.class_id == 0 and detection.confidence < 0.50:
        score += 0.35  # Likely FP drone detection
    
    # Bird confusion: any bird prediction is high-value review
    if detection.class_id == 1:
        score += 0.25  # Bird labels are scarce, every one matters
    
    # Rare class: helicopter predictions are always interesting
    if detection.class_id == 3:
        score += 0.20
    
    # New environment bonus (simplified: flag if not matching training distribution)
    # Use average pixel intensity as rough day/night proxy
    if detection.avg_brightness < 80 or detection.avg_brightness > 220:
        score += 0.10  # Likely dusk/night or overexposed — rare condition
    
    return score
```

**Budget: Label top 500 frames per cycle. Measure mAP lift per cycle. Stop when lift < 0.5 AP per 100 labels.**

---

### 11. Retraining Cadence

**Event-driven triggers (not calendar):**

| Trigger | Threshold | Action |
|---|---|---|
| New labeled data | > 500 verified labels since last train | Standard retrain |
| Bird class growth | Bird labels exceed 1,000 total | Priority retrain — class rebalancing |
| Helicopter class bootstrap | First 200+ helicopter labels ready | Priority retrain — new class |
| FP rate spike | Field test FP rate > baseline + 15% | Emergency retrain with new hard negs |
| New deployment site | Different geography/climate | Collect site data → retrain |
| Domain data threshold | > 200 turret camera frames labeled | Priority retrain — domain adaptation |
| Backstop | 90 days since last retrain | Review accumulated data → retrain if any |

**Colab training protocol (per-retrain):**

```
1. Pull latest labeled data from annotation tool
2. Run dedup on new data against existing training set
3. Assign new data to splits (respect video_id integrity)
4. Train: resume=False, start from yolo26s.pt (not previous best)
   → Why not fine-tune? Starting fresh avoids catastrophic forgetting
   → Exception: if only adding 500-1000 frames, fine-tune for 10-20 epochs
5. Run full eval on all test slices
6. Check promotion gates (§12)
7. If pass: export ONNX → save to Drive → deploy
8. Log everything: config, metrics, data version, model hash
```

---

### 12. Model Promotion Criteria

**No model deploys on the turret without passing all gates.**

**Gate 1 — Aggregate (must improve or maintain):**

| Metric | Minimum | Current Baseline |
|---|---|---|
| mAP@0.5 | ≥ previous model | 0.877 (inflated — rebaseline after dedup) |
| Precision at CONF=0.50 | ≥ 0.90 | TBD after recalibration |
| Recall at CONF=0.50 | ≥ 0.70 | TBD |

**Gate 2 — Per-class (no regressions):**

| Class | Metric | Minimum |
|---|---|---|
| Drone AP@0.5 | No regression > 2 AP | Current ~0.92 |
| Bird AP@0.5 | Must improve each version | Current ~0.15 (target >0.60) |
| Airplane AP@0.5 | No regression > 3 AP | Current ~0.65 |
| Helicopter AP@0.5 | Must exceed 0.40 once data exists | Current 0.00 |

**Gate 3 — Slice tests (deployment-critical):**

| Slice | Requirement |
|---|---|
| ground_to_air | mAP must be within 5 AP of aggregate |
| bird (FP rate) | < 10% of bird frames misclassified as drone |
| hard_neg (FP rate) | < 5 FPs per 1000 background frames at CONF=0.50 |
| small_object | Recall > 0.50 for objects < 32px |

**Gate 4 — Operational (Emre runs this):**

```
Run candidate model on turret with test drone for 30 min:
  □ Locks target within 2 seconds of appearance
  □ Maintains lock during occlusion (freeze → predict → re-acquire)
  □ No FP locks on birds/clouds during session
  □ Inference speed ≥ 30 FPS on Mac MPS (≥ 60 FPS target on Jetson)
  □ ONNX export succeeds and passes spot-check
```

**Promotion flow:**

```
Candidate model trained
  → Automated eval (Gates 1-3) — 30 min on Colab
  → If pass: export ONNX, copy to turret
  → Operational test (Gate 4) — 30 min on turret
  → If pass: promote to production
  → Update models/production/current symlink
  → Log in promotion_log.jsonl
```

---

### 13. Folder / Schema / Versioning Layout

```
rcws-turret/
├── models/
│   ├── production/
│   │   ├── current -> yolo26s_drone_v4_BEST.pt   # symlink to active
│   │   ├── yolo26s_drone_v3_BEST.pt               # previous (rollback)
│   │   ├── yolo26s_drone_v3_640.onnx
│   │   └── promotion_log.jsonl
│   └── experiments/
│       ├── exp_v4_bird_boost/
│       │   ├── config.yaml          # full training params
│       │   ├── metrics.json         # all gate results
│       │   ├── slice_report.json    # per-slice breakdown
│       │   └── weights/
│       └── exp_v5_helicopter/
│
├── data/
│   ├── raw/                          # IMMUTABLE — never modify
│   │   ├── maciullo/
│   │   │   ├── source_manifest.json  # provenance
│   │   │   └── images/
│   │   ├── mendeley/
│   │   ├── turret_captures/
│   │   │   ├── session_20260416/
│   │   │   │   ├── source_manifest.json
│   │   │   │   └── video/
│   │   │   └── session_20260420/
│   │   ├── youtube_cc_birds/
│   │   │   ├── source_manifest.json  # per-video license proof
│   │   │   └── videos/
│   │   └── social_media/             # quarantine area
│   │       ├── approved/             # license verified
│   │       └── pending/              # awaiting review
│   │
│   ├── extracted/                    # frames from video
│   │   ├── frames/
│   │   └── extraction_log.jsonl      # video_id → frame_id map
│   │
│   ├── dedup/
│   │   ├── kept/                     # unique images
│   │   ├── dedup_report.json         # clusters, decisions
│   │   └── phash_index.pkl           # for incremental dedup
│   │
│   ├── labeled/
│   │   ├── annotations/              # YOLO format txt files
│   │   ├── coco_annotations/         # COCO JSON (for tools that need it)
│   │   ├── qa_reports/               # per-batch QA results
│   │   └── ontology_v002.yaml        # locked class definitions
│   │
│   └── splits/
│       ├── split_v002.json           # {train: [ids], val: [ids], test: [ids]}
│       └── split_metadata.json       # method, stratification
│
├── active_learning/
│   ├── unlabeled_pool/               # turret footage awaiting scoring
│   ├── priority_queue.jsonl          # scored + sorted
│   ├── reviewed/                     # labeled → routes to data/labeled/
│   └── cycle_log.jsonl               # per-cycle: N labeled, mAP lift
│
├── hard_negatives/
│   ├── fp_bank/                      # confirmed FP images + correct labels
│   ├── bird_confusers/               # birds detected as drones
│   ├── sky_confusers/                # clouds, antennas, flare
│   └── mining_log.jsonl
│
├── configs/
│   ├── data.yaml                     # YOLO data config
│   ├── ontology_v002.yaml            # class definitions + rules
│   ├── labeling_guide.md             # annotator instructions
│   ├── approved_sources.yaml         # source registry
│   ├── split_policy.yaml             # split rules
│   ├── promotion_gates.yaml          # all thresholds
│   └── training_config.yaml          # default hyperparams
│
├── scripts/
│   ├── extract_frames.py             # video → keyframes
│   ├── dedup_pipeline.py             # pHash + CLIP dedup
│   ├── compute_priority.py           # active learning scoring
│   ├── mine_hard_negatives.py        # run model on background footage
│   ├── check_promotion_gates.py      # automated gate evaluation
│   ├── generate_split.py             # session-aware splitting
│   ├── audit_provenance.py           # verify all manifests
│   ├── download_cc_videos.py         # YouTube CC downloader
│   └── dataset_stats.py              # class distribution report
│
├── notebooks/
│   ├── rcws_yolo26_v4_complete.ipynb # current training notebook
│   └── rcws_yolo26_v5_pipeline.ipynb # new pipeline notebook (to build)
│
└── docs/
    ├── RCWS_PROJE_DEVIR.md           # project handover
    └── pipeline_changelog.md          # what changed per version
```

**Versioning rules:**

```
1. data/raw/ is APPEND-ONLY. Never delete or modify.
2. Every training run references: data_version, split_version, ontology_version, git commit
3. Every model artifact includes: training config + data hash + gate results
4. Use Google Drive as backup: RCWS_YOLO26/data_versions/ + RCWS_YOLO26/models/
5. Git tracks: scripts, configs, notebooks. NOT images or weights (too large)
6. For data versioning: simple JSON manifest per version (not DVC — overkill for your scale)
```

---

### 14. Top 10 Next Actions (Prioritized for Albatron)

| # | Action | Effort | Impact | What You'll Learn |
|---|---|---|---|---|
| **1** | **Run model on 30 min of YOUR turret camera footage.** Record video looking up at sky. Run yolo26s_v3 on it. Count every FP. This is your real-world baseline. | 2 hours | **HIGHEST** — establishes true performance | Exact FP rate in deployment domain |
| **2** | **Download 20 CC-licensed bird flight videos** (YouTube CC, Pexels). Extract frames. Run model. Every bird detected as "drone" = hard negative gold. Label 2,000 bird frames. | 3 days | **CRITICAL** — bird/drone confusion is your #1 production risk | Bird FP rate + 2000 new bird labels |
| **3** | **Run pHash dedup on existing 98K images.** Group by Hamming ≤ 4. Count duplicates. Re-split with video_id integrity. Re-eval model on clean split. | 1 day | **HIGH** — your metrics are probably inflated 5-15% | True mAP (probably 0.80-0.85, not 0.877) |
| **4** | **Create source_manifest.json for every existing dataset.** Audit Maciullo, Mendeley, Kaggle, NAbirds, tarlanahad, Zenodo, COCO for commercial-use license. Quarantine anything without clear license. | 1 day | **HIGH** for compliance — low effort | Which data you can legally use in production |
| **5** | **Record 1 hour of turret footage WITH your test drone** at varying distances (10m, 30m, 50m, 100m+). Label these frames. This is your most valuable training data. | 1 day | **HIGH** — directly closes domain gap | Ground-to-air drone labels in YOUR camera |
| **6** | **Collect 1,000+ helicopter frames** from YouTube CC + Flickr CC. Label them. You currently have ZERO helicopter training data. | 3-5 days | **HIGH** — fills a complete class gap | Helicopter class bootstrapped |
| **7** | **Add background_confuser class.** Record 30 min of empty sky, cloudy sky, buildings with antennas, trees. Run model. Label all FPs as confuser. Add to training. | 2 days | **HIGH** — fastest path to FP reduction | New class that teaches model what's NOT a target |
| **8** | **Build the active-learning scoring script.** After steps 1-7, you'll have a flow of turret footage. Automate: extract frames → score priority → queue for labeling. | 2 days | **MEDIUM-HIGH** — enables continuous improvement | Repeatable pipeline, not one-off collection |
| **9** | **Retrain with new data (v4 model).** After accumulating ≥ 2000 new bird, ≥ 200 helicopter, ≥ 1000 turret, ≥ 500 hard neg frames. Train on Colab. Run all promotion gates. | 2 days | **HIGH** — validates the entire pipeline | First pipeline-trained model |
| **10** | **Calibrate CONF_THRS on clean val set.** Plot precision-recall curve. Find threshold where precision ≥ 0.95. For RCWS, precision >> recall. | 2 hours | **MEDIUM** — directly affects operational behavior | Optimal operating point for weapon system |

---

## ASSUMPTIONS I'M CHALLENGING (Albatron-Specific)

**"Sosyal medyadan beslemek kolay ve hızlı."** — Social media is your riskiest data source. Twitter/X explicitly prohibits ML scraping since 2023. Telegram has no standard licensing. YouTube only works for CC-licensed content. For a savunma projesi, one bad image in training → legal exposure + SSB problems. Start with owned footage + CC-only sources. Add social media only with proper legal review.

**"98K görüntü yeterli, sadece dengelemek lazım."** — You don't need more drone images. You have 132K drone annotations. You need 50x more bird data, helicopter data from scratch, and ground-to-air viewpoint data. Targeted collection of 5K specific frames will outperform 50K more random internet images.

**"mAP 0.877 iyi bir başlangıç."** — After dedup and honest splitting, this will drop to ~0.80-0.85. And per-class breakdown will show bird AP near zero. The aggregate number is hiding severe per-class problems.

**"Colab T4 yeterli."** — For iteration, yes. But your final production model should train at IMG_SIZE=1280 for small drone detection at range. That needs A100 or better. Consider one Colab Pro+ run or a Lambda/RunPod GPU rental ($1-2/hour) for the final model.

**"Gemma 4 tehdit analizi gerekli."** — Gemma adds 3-4 seconds latency and 5.8GB memory. For a turret that needs to react in <2 seconds, this is too slow. Consider: YOLO26s confidence + tracking behavior (approaching/hovering/retreating from bbox trajectory) can provide 80% of Gemma's threat assessment at zero extra cost. Reserve Gemma for a separate non-real-time analysis channel.

---

## WHERE YOUR CURRENT SETUP IS FRAGILE

| Risk | Severity | Current State | Fix |
|---|---|---|---|
| 89 bird labels in 98K images | **CRITICAL** | Model will FP on every bird | Action #2: collect 5K+ bird frames |
| Top-down data, ground-to-air deployment | **CRITICAL** | Most training data is wrong viewpoint | Action #5: record turret footage |
| 0 helicopter labels | **HIGH** | Complete miss or misclass as drone | Action #6: collect helicopter data |
| No dedup, inflated metrics | **HIGH** | You think you're at 0.877, reality is lower | Action #3: dedup + re-eval |
| CONF_THRS=0.28 on weapon system | **HIGH** | Low threshold → high FP rate → false alarms | Action #10: recalibrate to precision ≥ 0.95 |
| No provenance audit | **HIGH** | Can't prove training data is licensed | Action #4: audit all sources |
| Single-person ML team | **MEDIUM** | Emre = single point of failure for all ML | Document everything (this doc), use pipeline scripts |
| No rollback plan | **MEDIUM** | If v4 model is worse, manual revert needed | Symlink-based promotion (§13) |
| Colab session instability | **MEDIUM** | Disconnects lose training progress | Checkpoint every 5 epochs (not 10), save to Drive |

---

## QUICK-START: First 48 Hours

```
Hour 0-2:   Record 30 min empty sky + 30 min with test drone from turret
Hour 2-4:   Run yolo26s_v3 on turret footage, count FPs, document results
Hour 4-8:   Download 10 CC bird flight videos, extract frames, run model
Hour 8-12:  Run pHash dedup on existing 98K dataset, measure duplicate rate
Hour 12-16: Create source_manifest.json for all existing data sources
Hour 16-24: Label turret footage (drone frames) + bird FPs
Hour 24-36: Label more birds, start helicopter search on YouTube CC
Hour 36-48: Generate new deduped split, re-eval model, establish TRUE baseline

After 48 hours you will have:
  ✓ Real-world FP rate (not Colab metrics)
  ✓ Honest deduped metrics
  ✓ 500+ new bird labels
  ✓ 200+ turret camera drone labels
  ✓ Source audit complete
  ✓ Clear picture of what v4 training needs
```
