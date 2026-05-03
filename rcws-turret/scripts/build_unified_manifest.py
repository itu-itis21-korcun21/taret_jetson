#!/usr/bin/env python3
"""
build_unified_manifest.py — Merge multiple labeled sources into one manifest.jsonl
suitable for generate_split.py.

For each source, derives:
  source_dataset       (provided per arg)
  video_id             (filename prefix heuristic — strip trailing digits)
  cluster_id           (optional; from dedup kept_manifest.jsonl)
  classes              (parsed from YOLO labels)
  orig_split           (preserved if source had its own train/val/test layout)

Usage:
  python scripts/build_unified_manifest.py \
      --source unified_drive   data/raw/_drive_sync/unified/datasets/unified \
      --source mendeley_drive  data/raw/_drive_sync/mendeley/Dataset \
      --out data/labeled/manifest_merged.jsonl \
      [--dedup-manifest data/dedup/unified_v002/kept_manifest.jsonl]

Convention: each source root contains <split>/images and <split>/labels
(YOLO format). Splits typically: train, val, valid, test.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def video_id_of(stem: str) -> str:
    """Heuristic: strip trailing _NNN or -NNN from filename so frames from one video group."""
    m = re.match(r"^(.*?)[_-]?\d{1,6}$", stem)
    return m.group(1) if m else stem


def load_classes(label_path: Path) -> list[int]:
    if not label_path.exists():
        return []
    out = []
    for line in label_path.read_text().splitlines():
        p = line.split()
        if p:
            try: out.append(int(p[0]))
            except: pass
    return out


def find_label(img_path: Path, source_root: Path) -> Path | None:
    """Find YOLO label for an image. Tries sibling labels/ first, then rglob."""
    sibling = img_path.parent.parent / "labels" / f"{img_path.stem}.txt"
    if sibling.exists():
        return sibling
    for cand in source_root.rglob(f"{img_path.stem}.txt"):
        return cand
    return None


def split_of(img_path: Path) -> str | None:
    for part in img_path.parts:
        p = part.lower()
        if p in {"train", "val", "valid", "test"}:
            return "val" if p == "valid" else p
    return None


def build_for_source(name: str, root: Path) -> list[dict]:
    out = []
    for img in sorted(root.rglob("*")):
        if img.suffix.lower() not in IMG_EXTS:
            continue
        if "__MACOSX" in img.parts or img.name.startswith("._"):
            continue
        lbl = find_label(img, root)
        cls = load_classes(lbl) if lbl else []
        rec = {
            "path": str(img),
            "label_path": str(lbl) if lbl else None,
            "source_dataset": name,
            "video_id": video_id_of(img.stem),
            "classes": cls,
            "orig_split": split_of(img),
        }
        out.append(rec)
    return out


def attach_clusters(records: list[dict], dedup_manifest: Path) -> int:
    """Merge cluster_id from dedup kept_manifest.jsonl by exact path match."""
    by_path: dict[str, int] = {}
    for line in dedup_manifest.read_text().splitlines():
        if not line.strip(): continue
        d = json.loads(line)
        by_path[d["path"]] = d["cluster_id"]
    n = 0
    for r in records:
        cid = by_path.get(r["path"])
        if cid is not None:
            r["cluster_id"] = cid
            n += 1
    return n


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", action="append", nargs=2, metavar=("NAME", "ROOT"),
                    required=True, help="repeatable: --source <name> <path>")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dedup-manifest", default=None,
                    help="optional dedup kept_manifest.jsonl to attach cluster_id")
    args = ap.parse_args()

    all_records: list[dict] = []
    per_source_counts: dict[str, int] = {}
    for name, root in args.source:
        recs = build_for_source(name, Path(root))
        all_records.extend(recs)
        per_source_counts[name] = len(recs)

    if args.dedup_manifest:
        n = attach_clusters(all_records, Path(args.dedup_manifest))
        print(f"attached cluster_id to {n}/{len(all_records)} records")

    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        for r in all_records:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(all_records)} records → {out}")
    print("per source:", per_source_counts)
    # quick class summary
    from collections import Counter
    cc = Counter()
    for r in all_records:
        for c in r["classes"]:
            cc[c] += 1
    print("class counts (boxes):", dict(cc))
    return 0


if __name__ == "__main__":
    sys.exit(main())
