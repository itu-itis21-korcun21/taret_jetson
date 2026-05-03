#!/usr/bin/env python3
"""
download_cc_videos.py — YouTube Creative-Commons-only video downloader.

Uses yt-dlp with a strict `license=Creative Commons` filter. Writes a
source_manifest.json per batch so audit_provenance.py accepts it.

Does NOT touch Twitter/X or Telegram — see §2 of the pipeline doc. Those
platforms require separate legal review.

Usage:
    python download_cc_videos.py \
        --query "bird in flight" "kuş uçuşu" \
        --out data/raw/youtube_cc_birds/session_20260420 \
        --max 20 --category bird

Prereq:
    pip install yt-dlp
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


def require_yt_dlp() -> str:
    path = shutil.which("yt-dlp")
    if not path:
        print("yt-dlp not found. Install with: pip install yt-dlp", file=sys.stderr)
        sys.exit(1)
    return path


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_yt_dlp(yt_dlp: str, query: str, out_dir: Path, max_results: int) -> list[Path]:
    """Search YouTube for CC-licensed videos matching the query."""
    out_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        yt_dlp,
        f"ytsearch{max_results}:{query}",
        "--match-filter", "license=Creative Commons",
        "--write-info-json",
        "--write-thumbnail",
        "-f", "bv*[height<=1080]+ba/b[height<=1080]",
        "-o", str(out_dir / "%(id)s" / "%(id)s.%(ext)s"),
        "--no-warnings",
        "--no-playlist",
        "--ignore-errors",
        "--quiet",
        "--print", "after_move:filepath",
    ]

    print(f"[yt-dlp] query='{query}' max={max_results}")
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    except FileNotFoundError:
        print("yt-dlp failed to launch", file=sys.stderr)
        return []

    if res.returncode != 0 and not res.stdout:
        print(res.stderr, file=sys.stderr)

    paths = [Path(line.strip()) for line in res.stdout.splitlines() if line.strip()]
    return [p for p in paths if p.exists() and p.suffix.lower() in {".mp4", ".mkv", ".webm"}]


def write_manifest(out_dir: Path, category: str, queries: list[str],
                   downloads: list[Path]) -> Path:
    """Emit a source_manifest.json accepted by audit_provenance.py."""
    items = []
    for p in downloads:
        # Find the info JSON yt-dlp wrote alongside the video
        info = p.with_suffix(".info.json")
        url = None
        license_type = None
        if info.exists():
            try:
                data = json.loads(info.read_text())
                url = data.get("webpage_url")
                license_type = data.get("license")
            except Exception:
                pass

        items.append({
            "video_path": str(p.relative_to(out_dir)),
            "source_url": url,
            "license_type": license_type or "CC-BY (declared by YouTube filter)",
            "sha256": sha256_of(p),
            "size_bytes": p.stat().st_size,
        })

    manifest = {
        "batch_id": f"YT-CC-{category.upper()}-{out_dir.name}",
        "source_tier": "T4_social_restricted",
        "source_platform": "youtube",
        "queries": queries,
        "license_type": "CC-BY",
        "license_verified_by": "download_cc_videos.py (yt-dlp license filter)",
        "download_date": datetime.now(timezone.utc).date().isoformat(),
        "approved_for": "training",
        "notes": f"Automated YouTube CC-license search. Category={category}.",
        "items": items,
    }
    path = out_dir / "source_manifest.json"
    path.write_text(json.dumps(manifest, indent=2))
    return path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--query", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max", type=int, default=20,
                    help="max videos per query")
    ap.add_argument("--category", required=True,
                    choices=["drone", "bird", "helicopter", "airplane", "other"])
    args = ap.parse_args()

    yt_dlp = require_yt_dlp()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    all_downloads: list[Path] = []
    for q in args.query:
        paths = run_yt_dlp(yt_dlp, q, out, args.max)
        all_downloads.extend(paths)

    if not all_downloads:
        print("No downloads succeeded.", file=sys.stderr)
        return 1

    manifest_path = write_manifest(out, args.category, args.query, all_downloads)
    print(f"Downloaded {len(all_downloads)} videos to {out}")
    print(f"Manifest: {manifest_path}")
    print("\nNext step: python scripts/extract_frames.py "
          f"{out} data/extracted/frames --category {args.category}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
