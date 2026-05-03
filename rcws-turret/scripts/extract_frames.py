#!/usr/bin/env python3
"""
extract_frames.py — Video → keyframes with SSIM dedup + per-video caps.

Usage:
    python extract_frames.py <input_dir_or_video> <output_dir> \
        [--fps 1] [--ssim 0.92] [--max-frames 100] [--min-side 416] \
        [--category drone|bird|helicopter|other]

Policy (from RCWS_ML_Pipeline_v2 §4):
  * 1 fps base extraction
  * drop if SSIM > 0.92 vs previous kept frame
  * drop if longest side < 416 px (below useful detection res for 640px training)
  * per-video caps: drone=100, bird=50, helicopter=30
  * tag all frames from same video with the same video_id for split integrity

Writes frames as <output_dir>/<video_id>_frame_<NNNNNN>.jpg
Appends a row per video to <output_dir>/../extraction_log.jsonl
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import cv2
from skimage.metrics import structural_similarity as ssim

# Per-category per-video caps
CATEGORY_CAPS = {
    "drone": 100,
    "bird": 50,
    "helicopter": 30,
    "other": 100,
}

VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}


def video_id_for(path: Path) -> str:
    """Stable short id from the video path + size."""
    h = hashlib.sha256()
    h.update(str(path.resolve()).encode())
    try:
        h.update(str(path.stat().st_size).encode())
    except FileNotFoundError:
        pass
    return h.hexdigest()[:12]


def extract_one(video_path: Path, output_dir: Path, fps_target: float,
                ssim_thresh: float, max_frames: int, min_side: int) -> dict:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return {"video": str(video_path), "error": "could_not_open"}

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    sample_interval = max(1, int(round(src_fps / fps_target)))
    vid = video_id_for(video_path)

    prev_gray = None
    frame_count = 0
    extracted = 0
    dropped_ssim = 0
    dropped_resolution = 0

    while cap.isOpened() and extracted < max_frames:
        ok, frame = cap.read()
        if not ok:
            break
        if frame_count % sample_interval != 0:
            frame_count += 1
            continue

        h, w = frame.shape[:2]
        if max(h, w) < min_side:
            dropped_resolution += 1
            frame_count += 1
            continue

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray_small = cv2.resize(gray, (320, 240))

        if prev_gray is not None:
            score = ssim(prev_gray, gray_small)
            if score > ssim_thresh:
                dropped_ssim += 1
                frame_count += 1
                continue

        prev_gray = gray_small
        out_name = f"{vid}_frame_{extracted:06d}.jpg"
        cv2.imwrite(str(output_dir / out_name), frame,
                    [cv2.IMWRITE_JPEG_QUALITY, 92])
        extracted += 1
        frame_count += 1

    cap.release()
    return {
        "video_path": str(video_path),
        "video_id": vid,
        "extracted": extracted,
        "dropped_ssim": dropped_ssim,
        "dropped_resolution": dropped_resolution,
        "src_fps": src_fps,
        "sample_interval": sample_interval,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input")
    p.add_argument("output_dir")
    p.add_argument("--fps", type=float, default=1.0)
    p.add_argument("--ssim", type=float, default=0.92)
    p.add_argument("--max-frames", type=int, default=None,
                   help="override category cap")
    p.add_argument("--min-side", type=int, default=416)
    p.add_argument("--category", choices=list(CATEGORY_CAPS), default="drone")
    args = p.parse_args()

    in_path = Path(args.input)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir.parent / "extraction_log.jsonl"

    cap = args.max_frames or CATEGORY_CAPS[args.category]

    videos = [in_path] if in_path.is_file() else sorted(
        x for x in in_path.rglob("*") if x.suffix.lower() in VIDEO_EXTS
    )
    if not videos:
        print(f"No videos found at {in_path}", file=sys.stderr)
        return 1

    total_extracted = 0
    with log_path.open("a", encoding="utf-8") as log:
        for v in videos:
            print(f"[extract] {v.name} (cap={cap})")
            rec = extract_one(v, out_dir, args.fps, args.ssim, cap, args.min_side)
            rec["category"] = args.category
            log.write(json.dumps(rec) + "\n")
            log.flush()
            if "error" in rec:
                print(f"  ERROR: {rec['error']}")
            else:
                print(f"  kept {rec['extracted']} | ssim-drop {rec['dropped_ssim']} | res-drop {rec['dropped_resolution']}")
                total_extracted += rec["extracted"]

    print(f"\nTotal frames extracted: {total_extracted}")
    print(f"Log: {log_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
