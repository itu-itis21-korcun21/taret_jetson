#!/usr/bin/env python3
"""
active_loop.py — End-to-end active-learning orchestrator for the RCWS pipeline.

Chains the existing scripts into one cycle:

    new_footage (video/images)
        │
        │  ingest
        ▼
    extract_frames → dedup → compute_priority
        │
        ├─► active_learning/unlabeled_pool/   (staged for human review)
        └─► active_learning/priority_queue.jsonl
                                │
                    (human labels in Roboflow/CVAT)
                                │
                          import-labels
                                │
                                ▼
                    data/labeled/manifest.jsonl   (training-ready)

Subcommands:
  ingest          — extract frames from a new source, dedup, score, stage
  import-labels   — pull labeled YOLO txt files back, merge into training manifest
  status          — show pool sizes, days since last retrain
  record-cycle    — append a completed retrain cycle to cycle_log.jsonl

Every cycle writes to active_learning/cycle_log.jsonl so retrain cadence (§11)
can be enforced:
    * >= 500 new labeled frames since last train  → standard retrain
    * >= 200 turret frames labeled                → priority retrain
    * bird labels exceeds 1000 total              → priority retrain
    * 90+ days since last retrain                 → backstop
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}


def run(cmd: list[str]) -> int:
    print(f"  $ {' '.join(cmd)}")
    return subprocess.call(cmd)


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


# ─────────────────────────────────────────────────────────────────────
# INGEST
# ─────────────────────────────────────────────────────────────────────
def cmd_ingest(args) -> int:
    src = Path(args.source).resolve()
    if not src.exists():
        print(f"Source not found: {src}", file=sys.stderr)
        return 1

    # 1. Provenance check — manifest must exist for non-turret sources
    manifest = src / "source_manifest.json"
    if args.tier != "T1_owned" and not manifest.exists():
        print(f"MISSING source_manifest.json at {src}", file=sys.stderr)
        print("  Run: python scripts/make_source_manifest.py --help", file=sys.stderr)
        if not args.skip_provenance_check:
            return 1

    # 2. Extract frames if there are videos
    frames_out = REPO / "data" / "extracted" / "frames" / args.session_id
    frames_out.mkdir(parents=True, exist_ok=True)

    has_videos = any(p.suffix.lower() in VIDEO_EXTS for p in src.rglob("*"))
    has_images = any(p.suffix.lower() in IMG_EXTS for p in src.rglob("*"))

    if has_videos:
        rc = run([
            sys.executable, str(REPO / "scripts" / "extract_frames.py"),
            str(src), str(frames_out),
            "--category", args.category,
            "--fps", str(args.fps),
        ])
        if rc != 0:
            print("extract_frames failed", file=sys.stderr)
            return rc
    elif has_images:
        # Images already extracted — symlink/copy into the session dir
        for p in src.rglob("*"):
            if p.suffix.lower() in IMG_EXTS:
                dest = frames_out / p.name
                if not dest.exists():
                    shutil.copy2(p, dest)
    else:
        print("No videos or images found in source", file=sys.stderr)
        return 1

    # 3. Dedup against session dir (incremental — doesn't touch legacy kept set)
    rc = run([
        sys.executable, str(REPO / "scripts" / "dedup_pipeline.py"),
        str(frames_out),
        "--out-dir", str(REPO / "data" / "dedup" / args.session_id),
        "--phash-hamming", "4",
    ])
    if rc != 0:
        print("dedup_pipeline failed", file=sys.stderr)
        return rc

    # 4. Priority scoring with current production model
    weights = REPO / "models" / "production" / "current"
    if not weights.exists():
        print(f"No production model at {weights}", file=sys.stderr)
        return 1

    queue_out = REPO / "active_learning" / "priority_queue.jsonl"
    rc = run([
        sys.executable, str(REPO / "scripts" / "compute_priority.py"),
        str(frames_out), str(weights.resolve()),
        "--out", str(queue_out),
        "--top-k", str(args.top_k),
    ])
    if rc != 0:
        print("compute_priority failed", file=sys.stderr)
        return rc

    # 5. Stage top-K into unlabeled_pool
    pool = REPO / "active_learning" / "unlabeled_pool" / args.session_id
    pool.mkdir(parents=True, exist_ok=True)
    copied = 0
    with queue_out.open() as f:
        for line in f:
            rec = json.loads(line)
            p = Path(rec["path"])
            if p.exists():
                dest = pool / p.name
                if not dest.exists():
                    shutil.copy2(p, dest)
                    copied += 1

    # 6. Log the ingest event
    log = REPO / "active_learning" / "cycle_log.jsonl"
    log.parent.mkdir(exist_ok=True)
    with log.open("a") as f:
        f.write(json.dumps({
            "event": "ingest",
            "timestamp": now_iso(),
            "session_id": args.session_id,
            "source": str(src),
            "category": args.category,
            "tier": args.tier,
            "frames_extracted_dir": str(frames_out),
            "frames_staged_for_label": copied,
        }) + "\n")

    print(f"\n[INGEST OK] {copied} frames staged at {pool}")
    print(f"Next: export to Roboflow/CVAT, label, then `active_loop.py import-labels {pool}`")
    return 0


# ─────────────────────────────────────────────────────────────────────
# IMPORT LABELS
# ─────────────────────────────────────────────────────────────────────
def cmd_import_labels(args) -> int:
    """Move labeled (image + YOLO txt) pairs from an input dir into
    data/labeled/ and append manifest entries."""
    in_dir = Path(args.labeled_dir).resolve()
    if not in_dir.exists():
        print(f"Input dir not found: {in_dir}", file=sys.stderr)
        return 1

    labeled_images = REPO / "data" / "labeled" / "images"
    labeled_annos = REPO / "data" / "labeled" / "annotations"
    labeled_images.mkdir(parents=True, exist_ok=True)
    labeled_annos.mkdir(parents=True, exist_ok=True)

    manifest_path = REPO / "data" / "labeled" / "manifest.jsonl"
    imported = 0
    empty_labels = 0

    with manifest_path.open("a") as mf:
        for img in sorted(in_dir.rglob("*")):
            if img.suffix.lower() not in IMG_EXTS:
                continue
            txt = img.with_suffix(".txt")
            if not txt.exists():
                # no label → skip (or route as "unlabeled remains")
                continue

            # Move files
            dest_img = labeled_images / img.name
            dest_txt = labeled_annos / (img.stem + ".txt")
            shutil.copy2(img, dest_img)
            shutil.copy2(txt, dest_txt)

            # Parse class ids from the YOLO txt
            classes = []
            for line in txt.read_text().splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    classes.append(int(line.split()[0]))
                except Exception:
                    pass
            if not classes:
                empty_labels += 1

            mf.write(json.dumps({
                "path": str(dest_img.relative_to(REPO)),
                "label_path": str(dest_txt.relative_to(REPO)),
                "source_dataset": args.source_dataset,
                "classes": classes,
                "tags": args.tags or [],
                "imported_at": now_iso(),
            }) + "\n")
            imported += 1

    # Log the import
    log = REPO / "active_learning" / "cycle_log.jsonl"
    with log.open("a") as f:
        f.write(json.dumps({
            "event": "import_labels",
            "timestamp": now_iso(),
            "source_dataset": args.source_dataset,
            "imported": imported,
            "empty_labels": empty_labels,
        }) + "\n")

    print(f"[IMPORT OK] {imported} labeled images added to manifest ({empty_labels} negatives)")
    print(f"Manifest: {manifest_path}")
    return 0


# ─────────────────────────────────────────────────────────────────────
# STATUS
# ─────────────────────────────────────────────────────────────────────
def cmd_status(args) -> int:
    log = REPO / "active_learning" / "cycle_log.jsonl"
    manifest = REPO / "data" / "labeled" / "manifest.jsonl"

    # Count labels since last retrain
    labeled_total = 0
    if manifest.exists():
        with manifest.open() as f:
            labeled_total = sum(1 for _ in f)

    events = []
    if log.exists():
        with log.open() as f:
            events = [json.loads(l) for l in f if l.strip()]

    last_retrain = None
    labels_since_retrain = 0
    for e in events:
        if e["event"] == "retrain_complete":
            last_retrain = e
            labels_since_retrain = 0
        elif e["event"] == "import_labels":
            labels_since_retrain += e.get("imported", 0)

    # Pool sizes
    pool_dir = REPO / "active_learning" / "unlabeled_pool"
    pool_size = sum(1 for p in pool_dir.rglob("*") if p.suffix.lower() in IMG_EXTS) if pool_dir.exists() else 0

    hn_dir = REPO / "hard_negatives"
    hn_size = sum(1 for p in hn_dir.rglob("*") if p.suffix.lower() in IMG_EXTS) if hn_dir.exists() else 0

    # Trigger analysis (from §11)
    triggers = []
    if labels_since_retrain >= 500:
        triggers.append(f"≥500 new labels ({labels_since_retrain}) → STANDARD RETRAIN")
    if last_retrain:
        age_days = (datetime.now(timezone.utc) -
                    datetime.fromisoformat(last_retrain["timestamp"].replace("Z", "+00:00"))).days
        if age_days >= 90:
            triggers.append(f"90+ days since last retrain ({age_days}d) → BACKSTOP RETRAIN")

    print("\n=== Active-learning status ===")
    print(f"  Labeled manifest total:      {labeled_total}")
    print(f"  Labels since last retrain:   {labels_since_retrain}")
    print(f"  Unlabeled pool:              {pool_size}")
    print(f"  Hard negatives pool:         {hn_size}")
    print(f"  Last retrain:                {last_retrain['timestamp'] if last_retrain else 'NEVER'}")
    if triggers:
        print(f"\n  TRIGGERED:")
        for t in triggers:
            print(f"    - {t}")
    else:
        print(f"\n  No retrain triggers active.")
    return 0


# ─────────────────────────────────────────────────────────────────────
# RECORD CYCLE
# ─────────────────────────────────────────────────────────────────────
def cmd_record_cycle(args) -> int:
    metrics = json.loads(Path(args.metrics).read_text())
    log = REPO / "active_learning" / "cycle_log.jsonl"
    log.parent.mkdir(exist_ok=True)

    with log.open("a") as f:
        f.write(json.dumps({
            "event": "retrain_complete",
            "timestamp": now_iso(),
            "experiment": args.experiment,
            "model_path": args.model_path,
            "metrics_file": str(Path(args.metrics).resolve()),
            "mAP_50": metrics.get("mAP_50"),
            "mAP_50_95": metrics.get("mAP_50_95"),
            "per_class": metrics.get("per_class"),
            "note": args.note or "",
        }) + "\n")

    print(f"[CYCLE LOGGED] {args.experiment}  mAP@0.5={metrics.get('mAP_50')}")
    return 0


# ─────────────────────────────────────────────────────────────────────
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="sub", required=True)

    pi = sub.add_parser("ingest", help="Extract → dedup → score a new source")
    pi.add_argument("source", help="Directory with videos or images")
    pi.add_argument("--session-id", required=True, help="e.g. session_20260420_ukraine_batch01")
    pi.add_argument("--category", choices=["drone", "bird", "helicopter", "airplane", "other"], default="drone")
    pi.add_argument("--tier", default="T3_cc_licensed",
                    help="Source tier from approved_sources.yaml")
    pi.add_argument("--fps", type=float, default=1.0)
    pi.add_argument("--top-k", type=int, default=500)
    pi.add_argument("--skip-provenance-check", action="store_true",
                    help="Not recommended — use only for T1 owned footage without manifest yet")
    pi.set_defaults(func=cmd_ingest)

    pl = sub.add_parser("import-labels", help="Merge labeled YOLO txt + images into training manifest")
    pl.add_argument("labeled_dir")
    pl.add_argument("--source-dataset", required=True,
                    help="e.g. ukraine_open_combat_batch01 (matches approved_sources.yaml)")
    pl.add_argument("--tags", nargs="*", default=[],
                    help="e.g. ground_to_air night combat")
    pl.set_defaults(func=cmd_import_labels)

    ps = sub.add_parser("status", help="Show pool sizes + retrain triggers")
    ps.set_defaults(func=cmd_status)

    pr = sub.add_parser("record-cycle", help="Log a completed retrain cycle")
    pr.add_argument("--metrics", required=True, help="metrics.json from the training run")
    pr.add_argument("--experiment", required=True, help="e.g. exp_v5_clean_split")
    pr.add_argument("--model-path", required=True)
    pr.add_argument("--note", default="")
    pr.set_defaults(func=cmd_record_cycle)

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
