#!/usr/bin/env python3
"""
compute_priority.py — Score unlabeled frames for active-learning review.

Priority signals (from §10):
  1. Uncertainty  (low confidence = high priority)
  2. FP suspect  (class=drone & conf in [0.28, 0.50])
  3. Bird confusion  (any bird prediction, scarce class)
  4. Rare class  (helicopter prediction)
  5. OOD-ish brightness  (dusk/night/overexposed proxy)

Budget: label top 500 frames per cycle. Measure mAP lift per cycle.
Stop when lift < 0.5 AP per 100 labels.

Usage:
    python compute_priority.py <frames_dir> <weights_path> \
        [--out active_learning/priority_queue.jsonl] \
        [--conf 0.20] [--top-k 500]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

CLASS_DRONE, CLASS_BIRD, CLASS_AIRPLANE, CLASS_HELI = 0, 1, 2, 3


def compute_priority(detections, avg_brightness: float) -> float:
    """Higher score = review first. Max score ≈ 1.0 if no detections (curiosity)."""
    if not detections:
        # An empty prediction on a frame the operator kept is interesting too
        score = 0.15
        if avg_brightness < 80 or avg_brightness > 220:
            score += 0.10
        return score

    score = 0.0
    for d in detections:
        uncertainty = 1.0 - d["confidence"]
        score += 0.30 * uncertainty

        if d["class_id"] == CLASS_DRONE and d["confidence"] < 0.50:
            score += 0.35   # likely FP drone

        if d["class_id"] == CLASS_BIRD:
            score += 0.25   # bird labels are scarce

        if d["class_id"] == CLASS_HELI:
            score += 0.20   # rare class

    # OOD brightness proxy — dusk, night, overexposed
    if avg_brightness < 80 or avg_brightness > 220:
        score += 0.10

    return float(score)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("frames_dir")
    ap.add_argument("weights")
    ap.add_argument("--out", default="active_learning/priority_queue.jsonl")
    ap.add_argument("--conf", type=float, default=0.20,
                    help="inference confidence floor (keep even low-confidence dets for scoring)")
    ap.add_argument("--iou", type=float, default=0.45)
    ap.add_argument("--top-k", type=int, default=500,
                    help="truncate output to top-K scored frames")
    ap.add_argument("--device", default=None,
                    help="torch device: cuda, mps, cpu. Default: auto.")
    args = ap.parse_args()

    try:
        from ultralytics import YOLO
    except ImportError:
        print("Requires `pip install ultralytics`.", file=sys.stderr)
        return 1

    frames_dir = Path(args.frames_dir)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    images = sorted(p for p in frames_dir.rglob("*") if p.suffix.lower() in IMG_EXTS)
    if not images:
        print(f"No images under {frames_dir}", file=sys.stderr)
        return 1

    model = YOLO(args.weights)
    results = model.predict(
        source=[str(p) for p in images],
        conf=args.conf,
        iou=args.iou,
        device=args.device,
        verbose=False,
        stream=True,
    )

    scored = []
    for img_path, res in zip(images, results):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        avg_brightness = float(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).mean())

        dets = []
        if res.boxes is not None and len(res.boxes) > 0:
            for box, conf, cls in zip(
                res.boxes.xyxy.cpu().numpy(),
                res.boxes.conf.cpu().numpy(),
                res.boxes.cls.cpu().numpy(),
            ):
                dets.append({
                    "xyxy": [float(x) for x in box],
                    "confidence": float(conf),
                    "class_id": int(cls),
                })

        score = compute_priority(dets, avg_brightness)
        scored.append({
            "path": str(img_path),
            "score": score,
            "avg_brightness": avg_brightness,
            "detections": dets,
        })

    scored.sort(key=lambda r: r["score"], reverse=True)
    scored = scored[:args.top_k]

    with out_path.open("w", encoding="utf-8") as f:
        for rec in scored:
            f.write(json.dumps(rec) + "\n")

    print(f"Wrote top {len(scored)} of {len(images)} to {out_path}")
    if scored:
        print(f"Score range: {scored[-1]['score']:.3f} .. {scored[0]['score']:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
