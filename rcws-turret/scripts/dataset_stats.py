#!/usr/bin/env python3
"""
dataset_stats.py — Per-class + per-source distribution report for a labeled set.

Reads a manifest.jsonl (same format generate_split.py consumes) and emits:
  * total images + boxes
  * per-class box counts + imbalance ratio
  * per-source (dataset) image counts
  * per-source × per-class cross-tab
  * box-size histogram (small/medium/large by longest side)

Usage:
    python dataset_stats.py --manifest data/labeled/manifest.jsonl \
        --out data/labeled/qa_reports/stats_latest.json
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

CLASS_NAMES = {0: "drone", 1: "bird", 2: "airplane", 3: "helicopter", 4: "background_confuser"}


def bbox_size_bucket(longest_side_px: float) -> str:
    if longest_side_px < 32:
        return "tiny_<32px"
    if longest_side_px < 96:
        return "small_<96px"
    if longest_side_px < 256:
        return "medium_<256px"
    return "large_>=256px"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", default="data/labeled/qa_reports/stats_latest.json")
    args = ap.parse_args()

    records = [json.loads(l) for l in Path(args.manifest).read_text().splitlines() if l.strip()]

    class_boxes = Counter()
    source_imgs = Counter()
    source_class = defaultdict(Counter)
    size_hist = Counter()
    total_boxes = 0
    total_images = len(records)

    for r in records:
        src = r.get("source_dataset", "unknown")
        source_imgs[src] += 1
        for cls in r.get("classes", []):
            class_boxes[cls] += 1
            source_class[src][cls] += 1
            total_boxes += 1
        for box in r.get("bboxes_px", []):   # [x, y, w, h] in pixels, optional
            if len(box) == 4:
                size_hist[bbox_size_bucket(max(box[2], box[3]))] += 1

    # Imbalance: ratio of max/min class count
    counts = [class_boxes.get(c, 0) for c in range(5)]
    nonzero = [c for c in counts if c > 0]
    imbalance = (max(nonzero) / min(nonzero)) if len(nonzero) >= 2 else None

    report = {
        "total_images": total_images,
        "total_boxes": total_boxes,
        "per_class_boxes": {CLASS_NAMES.get(k, str(k)): v for k, v in class_boxes.items()},
        "per_class_pct": {
            CLASS_NAMES.get(k, str(k)): round(v / max(total_boxes, 1) * 100, 2)
            for k, v in class_boxes.items()
        },
        "imbalance_ratio_max_over_min": imbalance,
        "per_source_images": dict(source_imgs),
        "per_source_class_boxes": {
            src: {CLASS_NAMES.get(c, str(c)): n for c, n in cc.items()}
            for src, cc in source_class.items()
        },
        "box_size_histogram": dict(size_hist),
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))

    print(f"\n=== Dataset stats ===")
    print(f"  Images: {total_images}   Boxes: {total_boxes}")
    print(f"  Per class:")
    for k, v in sorted(class_boxes.items()):
        pct = report["per_class_pct"].get(CLASS_NAMES.get(k, str(k)), 0)
        print(f"    {CLASS_NAMES.get(k, k):>20}: {v:>8}  ({pct:5.2f}%)")
    if imbalance is not None:
        print(f"  Imbalance max/min: {imbalance:.1f}x")
    print(f"  Per source image counts:")
    for src, n in sorted(source_imgs.items(), key=lambda kv: -kv[1]):
        print(f"    {src:>25}: {n}")
    print(f"\nReport: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
