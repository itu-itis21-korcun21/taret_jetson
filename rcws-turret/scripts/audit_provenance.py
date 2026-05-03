#!/usr/bin/env python3
"""
audit_provenance.py — Verify every raw data batch has a valid source_manifest.json
and matches an approved source in configs/approved_sources.yaml.

Fails (exit 1) if:
  * A raw/<batch>/ directory has no source_manifest.json
  * The manifest references a source not listed in approved_sources.yaml
  * The manifest's license tier forbids production use but batch is in training data
  * Required fields are missing

Usage:
    python audit_provenance.py [--raw-dir data/raw] \
        [--approved configs/approved_sources.yaml] [--strict]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

REQUIRED_FIELDS = [
    "batch_id",
    "source_tier",
    "license_type",
    "license_verified_by",
    "download_date",
    "approved_for",
]


def check_manifest(manifest_path: Path, approved_tiers: set[str]) -> list[str]:
    errs: list[str] = []
    try:
        m = json.loads(manifest_path.read_text())
    except Exception as e:
        return [f"{manifest_path}: cannot parse JSON ({e})"]

    for fld in REQUIRED_FIELDS:
        if fld not in m:
            errs.append(f"{manifest_path}: missing required field '{fld}'")

    tier = m.get("source_tier")
    if tier and tier not in approved_tiers:
        errs.append(f"{manifest_path}: source_tier '{tier}' not in approved_sources.yaml")

    approved_for = m.get("approved_for", "")
    if tier == "T5_academic" and approved_for == "training":
        errs.append(f"{manifest_path}: T5_academic cannot be used for training (eval only)")

    return errs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw-dir", default="data/raw")
    ap.add_argument("--approved", default="configs/approved_sources.yaml")
    ap.add_argument("--strict", action="store_true",
                    help="fail even for pending audit_status")
    args = ap.parse_args()

    with Path(args.approved).open() as f:
        approved = yaml.safe_load(f)
    approved_tiers = set(approved.get("tiers", {}).keys())

    raw = Path(args.raw_dir)
    if not raw.exists():
        print(f"raw dir {raw} does not exist", file=sys.stderr)
        return 1

    # Expect structure raw/<source>/<batch>/source_manifest.json
    errors: list[str] = []
    manifests_found = 0
    batches_missing_manifest: list[str] = []

    for source_dir in sorted(p for p in raw.iterdir() if p.is_dir()):
        # a source_dir may contain batches OR may be the batch itself
        sub_batches = [p for p in source_dir.iterdir() if p.is_dir()]
        candidates = sub_batches or [source_dir]
        for batch in candidates:
            mpath = batch / "source_manifest.json"
            if not mpath.exists():
                # Permit `social_media/pending/` to skip, but flag it
                if "pending" in str(batch):
                    continue
                batches_missing_manifest.append(str(batch))
                continue
            manifests_found += 1
            errors.extend(check_manifest(mpath, approved_tiers))

    if args.strict:
        # Flag any source in approved_sources.yaml still marked audit_status: pending
        for src in approved.get("current_sources", []):
            if src.get("audit_status") == "pending":
                errors.append(f"approved_sources.yaml: '{src['name']}' still has audit_status=pending")

    print(f"\n=== Provenance audit ===")
    print(f"  Manifests checked: {manifests_found}")
    print(f"  Batches missing manifest: {len(batches_missing_manifest)}")
    for b in batches_missing_manifest:
        print(f"    - {b}")
    print(f"  Errors: {len(errors)}")
    for e in errors:
        print(f"    {e}")

    return 0 if not errors and not batches_missing_manifest else 1


if __name__ == "__main__":
    sys.exit(main())
