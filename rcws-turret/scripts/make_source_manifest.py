#!/usr/bin/env python3
"""
make_source_manifest.py — Generate source_manifest.json stub for a dataset batch.

Every batch entering data/raw/ must have a manifest that audit_provenance.py
accepts. This tool writes the stub; you fill in the license details.

Usage:
    python make_source_manifest.py \
        --dir data/raw/maciullo \
        --batch-id MACIULLO-2026-001 \
        --tier T3_cc_licensed \
        --license-type CC-BY-4.0 \
        --source-url "https://example.com/dataset" \
        --approved-for training \
        --verified-by emre
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}

VALID_TIERS = {
    "T1_owned", "T2_licensed", "T3_cc_licensed",
    "T4_social_restricted", "T5_academic",
}


def dir_stats(root: Path) -> dict:
    n_images = n_videos = 0
    total_bytes = 0
    for p in root.rglob("*"):
        if p.is_file():
            s = p.suffix.lower()
            if s in IMG_EXTS:
                n_images += 1
            elif s in VIDEO_EXTS:
                n_videos += 1
            try:
                total_bytes += p.stat().st_size
            except OSError:
                pass
    return {"n_images": n_images, "n_videos": n_videos, "total_bytes": total_bytes}


def content_hash(root: Path, sample: int = 50) -> str:
    """SHA-256 over a stable sample of filenames + sizes (fast audit-friendly hash)."""
    items = []
    for p in sorted(root.rglob("*"))[:sample]:
        if p.is_file():
            items.append(f"{p.relative_to(root)}:{p.stat().st_size}")
    h = hashlib.sha256("\n".join(items).encode()).hexdigest()
    return h


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", required=True, help="Batch directory (under data/raw/)")
    ap.add_argument("--batch-id", required=True)
    ap.add_argument("--tier", required=True, choices=sorted(VALID_TIERS))
    ap.add_argument("--license-type", required=True,
                    help="e.g. CC-BY-4.0, CC0, commercial_license_on_file, academic_non_commercial")
    ap.add_argument("--license-url", default=None)
    ap.add_argument("--source-url", default=None)
    ap.add_argument("--source-platform", default=None)
    ap.add_argument("--approved-for", default="training",
                    choices=["training", "eval_only", "deploy"])
    ap.add_argument("--verified-by", required=True)
    ap.add_argument("--notes", default="")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    root = Path(args.dir)
    if not root.exists():
        print(f"Directory not found: {root}", file=sys.stderr)
        return 1

    out = root / "source_manifest.json"
    if out.exists() and not args.overwrite:
        print(f"{out} exists. Pass --overwrite to replace.", file=sys.stderr)
        return 1

    stats = dir_stats(root)
    manifest = {
        "batch_id": args.batch_id,
        "source_tier": args.tier,
        "source_platform": args.source_platform,
        "source_urls": [args.source_url] if args.source_url else [],
        "license_type": args.license_type,
        "license_url": args.license_url,
        "license_verified_by": args.verified_by,
        "download_date": datetime.now(timezone.utc).date().isoformat(),
        "content_hash_sha256_sample": content_hash(root),
        "approved_for": args.approved_for,
        "counts": stats,
        "notes": args.notes,
    }
    out.write_text(json.dumps(manifest, indent=2))
    print(f"Wrote {out}")
    print(f"  tier={args.tier}  license={args.license_type}  approved_for={args.approved_for}")
    print(f"  images={stats['n_images']}  videos={stats['n_videos']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
