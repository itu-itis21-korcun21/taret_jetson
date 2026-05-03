#!/usr/bin/env python3
"""
mine_hard_negatives.py — Run the current model on known-negative footage;
every detection is a false positive = hard-negative training sample.

Use cases (from §9):
  Phase 1: empty-sky turret recordings
  Phase 2: CC-licensed bird footage (every 'drone' on a bird = critical hard neg)
  Phase 3: challenging backgrounds (clouds, antennas, trees, sunset, flare)

Usage:
    python mine_hard_negatives.py <frames_or_video_dir> <weights_path> \
        --pool bird_confusers|sky_confusers|fp_bank \
        [--conf 0.25] [--out-dir hard_negatives]

Outputs:
  * frames saved under hard_negatives/<pool>/ with preserved filenames
  * YOLO txt sidecar files with empty labels (it's a negative)
    OR with class=4 (background_confuser) if --label-as-confuser
  * entry appended to hard_negatives/mining_log.jsonl
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"}


def run_on_image(model, img_path: Path, conf: float, iou: float, device) -> list[dict]:
    res = model.predict(str(img_path), conf=conf, iou=iou, device=device,
                        verbose=False)[0]
    dets = []
    if res.boxes is not None and len(res.boxes) > 0:
        for box, c, cls in zip(
            res.boxes.xyxy.cpu().numpy(),
            res.boxes.conf.cpu().numpy(),
            res.boxes.cls.cpu().numpy(),
        ):
            dets.append({"xyxy": box.tolist(), "conf": float(c), "cls": int(cls)})
    return dets


def save_negative(img_path: Path, out_dir: Path, dets: list[dict],
                  label_as_confuser: bool, img_w: int, img_h: int) -> None:
    out_img = out_dir / img_path.name
    shutil.copy2(img_path, out_img)
    out_txt = out_dir / (img_path.stem + ".txt")
    if label_as_confuser and dets:
        # Tag each FP box as class 4 (background_confuser)
        lines = []
        for d in dets:
            x1, y1, x2, y2 = d["xyxy"]
            cx = (x1 + x2) / 2 / img_w
            cy = (y1 + y2) / 2 / img_h
            w = (x2 - x1) / img_w
            h = (y2 - y1) / img_h
            lines.append(f"4 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
        out_txt.write_text("\n".join(lines) + "\n")
    else:
        # Empty label = hard negative (no objects)
        out_txt.write_text("")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source_dir")
    ap.add_argument("weights")
    ap.add_argument("--pool", required=True,
                    choices=["fp_bank", "bird_confusers", "sky_confusers"])
    ap.add_argument("--out-dir", default="hard_negatives")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.45)
    ap.add_argument("--device", default=None)
    ap.add_argument("--label-as-confuser", action="store_true",
                    help="assign class 4 (background_confuser) to every FP box "
                         "instead of saving an empty label")
    args = ap.parse_args()

    try:
        from ultralytics import YOLO
        from PIL import Image
    except ImportError:
        print("Requires ultralytics + pillow.", file=sys.stderr)
        return 1

    src = Path(args.source_dir)
    out_pool = Path(args.out_dir) / args.pool
    out_pool.mkdir(parents=True, exist_ok=True)
    log = Path(args.out_dir) / "mining_log.jsonl"

    # Gather image paths. Videos are not auto-extracted here; run extract_frames.py first.
    images = sorted(p for p in src.rglob("*") if p.suffix.lower() in IMG_EXTS)
    videos = [p for p in src.rglob("*") if p.suffix.lower() in VIDEO_EXTS]
    if videos:
        print(f"NOTE: {len(videos)} videos under {src}. Run extract_frames.py first, "
              f"then re-point this at the extracted frames dir.", file=sys.stderr)

    if not images:
        print(f"No images under {src}", file=sys.stderr)
        return 1

    model = YOLO(args.weights)

    saved = 0
    total_fps = 0
    per_class = {0: 0, 1: 0, 2: 0, 3: 0}
    for p in images:
        try:
            with Image.open(p) as im:
                w, h = im.size
        except Exception:
            continue
        dets = run_on_image(model, p, args.conf, args.iou, args.device)
        if not dets:
            continue  # not a hard negative — model correctly ignored it
        for d in dets:
            per_class[d["cls"]] = per_class.get(d["cls"], 0) + 1
        total_fps += len(dets)
        save_negative(p, out_pool, dets, args.label_as_confuser, w, h)
        saved += 1

    with log.open("a", encoding="utf-8") as f:
        f.write(json.dumps({
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "pool": args.pool,
            "source_dir": str(src),
            "weights": args.weights,
            "conf_thres": args.conf,
            "images_scanned": len(images),
            "hard_negatives_saved": saved,
            "total_fp_boxes": total_fps,
            "fps_by_class": per_class,
            "label_as_confuser": args.label_as_confuser,
        }) + "\n")

    print(f"Saved {saved} hard-negative images ({total_fps} FP boxes) to {out_pool}")
    print(f"FPs by class: {per_class}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
