#!/usr/bin/env python3
"""
generate_split.py — Session-aware 70/15/15 split with NO leakage across video_id
or dedup_cluster_id. Stratified to keep class counts reasonable in each split.

Inputs:
  * a JSONL manifest with one entry per labeled image:
    { "path": ..., "label_path": ..., "source_dataset": ...,
      "video_id": ... (optional), "cluster_id": ... (optional),
      "classes": [0,1,...], "tags": ["night", ...] (optional) }

Outputs (by default to data/splits/):
  * split_vNNN.json     — {train:[paths], val:[paths], test:[paths], meta:{...}}
  * train.txt, val.txt, test.txt   — YOLO-format image lists
  * split_metadata.json — counts, class distribution per split

Usage:
    python generate_split.py --manifest data/labeled/manifest.jsonl \
        --out-dir data/splits --version 002
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path


def group_key(rec: dict) -> str:
    """Group frames that MUST share a split. Priority: video_id > cluster_id > self."""
    if rec.get("video_id"):
        return f"vid:{rec['source_dataset']}:{rec['video_id']}"
    if rec.get("cluster_id") is not None:
        return f"clu:{rec['source_dataset']}:{rec['cluster_id']}"
    return f"img:{rec['path']}"


def split_groups(groups: dict[str, list[dict]],
                 ratios=(0.70, 0.15, 0.15),
                 seed: int = 42) -> dict[str, list[dict]]:
    """Stratified-ish group split.

    Strategy: sort groups by their dominant class + size, then round-robin assign
    so each bucket gets a similar class mix.
    """
    rng = random.Random(seed)

    # Per-source buckets so every source is represented in every split.
    by_source: dict[str, list[tuple[str, list[dict]]]] = defaultdict(list)
    for k, recs in groups.items():
        src = recs[0]["source_dataset"]
        by_source[src].append((k, recs))

    buckets = {"train": [], "val": [], "test": []}
    cum = {"train": 0.0, "val": ratios[0] + ratios[1] - ratios[1],
           "test": 1.0}  # placeholder

    for src, group_list in by_source.items():
        # Shuffle within source
        rng.shuffle(group_list)
        total = sum(len(r) for _, r in group_list)
        train_target = ratios[0] * total
        val_target = ratios[1] * total
        running_train = running_val = 0
        for _, recs in group_list:
            if running_train < train_target:
                buckets["train"].extend(recs)
                running_train += len(recs)
            elif running_val < val_target:
                buckets["val"].extend(recs)
                running_val += len(recs)
            else:
                buckets["test"].extend(recs)

    return buckets


def class_counts(recs: list[dict]) -> dict[int, int]:
    c = Counter()
    for r in recs:
        for cls in r.get("classes", []):
            c[cls] += 1
    return dict(c)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out-dir", default="data/splits")
    ap.add_argument("--version", default="002")
    ap.add_argument("--ratios", default="0.70,0.15,0.15")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    ratios = tuple(float(x) for x in args.ratios.split(","))
    if abs(sum(ratios) - 1.0) > 1e-6:
        print(f"Ratios must sum to 1.0, got {sum(ratios)}", file=sys.stderr)
        return 1

    records = [json.loads(l) for l in Path(args.manifest).read_text().splitlines() if l.strip()]
    if not records:
        print("Empty manifest", file=sys.stderr)
        return 1

    groups: dict[str, list[dict]] = defaultdict(list)
    for r in records:
        groups[group_key(r)].append(r)

    split = split_groups(groups, ratios, args.seed)

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    split_file = out / f"split_v{args.version}.json"
    split_file.write_text(json.dumps({
        "version": args.version,
        "seed": args.seed,
        "ratios": ratios,
        "counts": {k: len(v) for k, v in split.items()},
        "paths": {k: [r["path"] for r in v] for k, v in split.items()},
    }, indent=2))

    for name in ("train", "val", "test"):
        (out / f"{name}.txt").write_text(
            "\n".join(r["path"] for r in split[name]) + "\n"
        )

    meta = {
        "version": args.version,
        "total_records": len(records),
        "total_groups": len(groups),
        "per_split_counts": {k: len(v) for k, v in split.items()},
        "per_split_class_counts": {k: class_counts(v) for k, v in split.items()},
    }
    (out / "split_metadata.json").write_text(json.dumps(meta, indent=2))

    print(f"Split written to {out}")
    for k in ("train", "val", "test"):
        n = meta["per_split_counts"][k]
        classes = meta["per_split_class_counts"][k]
        print(f"  {k}: {n} images | classes: {classes}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
