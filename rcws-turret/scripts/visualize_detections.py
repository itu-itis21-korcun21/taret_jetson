#!/usr/bin/env python3
"""
visualize_detections.py — Overlay detection bboxes + scores onto frames.

Reads JSONL produced by detect_inference.py and renders overlay PNGs (or a single
MP4 for video sources). Pure visualization — no UI, no interaction, no decision.

Usage:
    python scripts/visualize_detections.py \
        --detections detections.jsonl \
        --out-dir reports/v3_overlays \
        [--max 50] [--gt-labels-root path/to/labels] \
        [--video-out reports/v3_overlay.mp4 --fps 25]

If --gt-labels-root is provided, GT boxes are drawn (green) alongside predictions
(class-coloured). FP regions (pred without matching GT at IoU≥0.5) are tagged with
a red "FP" label so visual review of bird→drone confusion is easy.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Class palette (RGB) — stable per class index
PALETTE = [
    (220, 60, 60),    # 0 drone
    (60, 200, 60),    # 1 bird
    (60, 130, 220),   # 2 airplane
    (240, 180, 40),   # 3 helicopter
    (180, 60, 200),   # 4 background_confuser / other
]
GT_COLOR = (0, 255, 0)
FP_COLOR = (255, 0, 0)


def _load_font(size: int = 14):
    for fn in ("/System/Library/Fonts/Supplemental/Arial.ttf",
               "/Library/Fonts/Arial.ttf",
               "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(fn, size)
        except Exception:
            continue
    return ImageFont.load_default()


def _iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    ua = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    ub = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    return inter / (ua + ub - inter) if (ua + ub - inter) > 0 else 0.0


def _read_yolo(label_path: Path, w: int, h: int):
    out = []
    if not label_path.exists():
        return out
    for line in label_path.read_text().splitlines():
        p = line.split()
        if len(p) < 5: continue
        cls = int(p[0]); cx, cy, bw, bh = (float(x) for x in p[1:5])
        x1 = (cx - bw/2) * w; y1 = (cy - bh/2) * h
        x2 = (cx + bw/2) * w; y2 = (cy + bh/2) * h
        out.append({"cls": cls, "xyxy": [x1, y1, x2, y2]})
    return out


def _draw_box(draw, xyxy, color, label, font, width=3):
    x1, y1, x2, y2 = xyxy
    draw.rectangle([x1, y1, x2, y2], outline=color, width=width)
    if label:
        # text background
        bbox = draw.textbbox((x1, max(0, y1 - 16)), label, font=font)
        draw.rectangle([bbox[0]-2, bbox[1]-2, bbox[2]+2, bbox[3]+2], fill=color)
        draw.text((x1, max(0, y1 - 16)), label, fill=(255, 255, 255), font=font)


def render_one(rec: dict, gt_labels_root: Path | None) -> Image.Image | None:
    img_path = Path(rec["frame_path"])
    if not img_path.exists():
        return None
    im = Image.open(img_path).convert("RGB")
    w, h = im.size
    draw = ImageDraw.Draw(im)
    font = _load_font(14)
    small = _load_font(11)

    # GT
    gt = []
    if gt_labels_root:
        # try same-folder labels/ first
        candidates = [
            img_path.parent.parent / "labels" / f"{img_path.stem}.txt",
            gt_labels_root / f"{img_path.stem}.txt",
        ]
        lbl = next((p for p in candidates if p.exists()), None)
        if lbl is None:
            for cand in gt_labels_root.rglob(f"{img_path.stem}.txt"):
                lbl = cand; break
        if lbl:
            gt = _read_yolo(lbl, w, h)

    for g in gt:
        _draw_box(draw, g["xyxy"], GT_COLOR, f"GT:{g['cls']}", small, width=2)

    # Predictions
    for d in rec.get("detections", []):
        c = int(d["cls"])
        color = PALETTE[c % len(PALETTE)]
        score = float(d["score"])
        label = f"{d.get('cls_name', c)} {score:.2f}"
        # FP if no matching GT at IoU≥0.5 (regardless of class)
        is_fp = gt and max((_iou(d["xyxy"], g["xyxy"]) for g in gt), default=0.0) < 0.5
        if is_fp:
            label = "FP " + label
            color = FP_COLOR
        _draw_box(draw, d["xyxy"], color, label, small, width=3)

    # Header
    n_gt = len(gt); n_dt = len(rec.get("detections", []))
    header = f"{img_path.name}  GT={n_gt}  pred={n_dt}"
    bbox = draw.textbbox((6, 6), header, font=font)
    draw.rectangle([bbox[0]-3, bbox[1]-3, bbox[2]+3, bbox[3]+3], fill=(0, 0, 0))
    draw.text((6, 6), header, fill=(255, 255, 255), font=font)
    return im


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--detections", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--max", type=int, default=0, help="Cap frames rendered (0 = all)")
    ap.add_argument("--gt-labels-root", default=None)
    ap.add_argument("--video-out", default=None, help="If set, encode all frames into one MP4")
    ap.add_argument("--fps", type=int, default=25)
    ap.add_argument("--only-fp", action="store_true",
                    help="Only render frames where pred has no GT match (visual FP review)")
    args = ap.parse_args()

    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    gt_root = Path(args.gt_labels_root) if args.gt_labels_root else None

    recs = [json.loads(l) for l in Path(args.detections).read_text().splitlines() if l.strip()]
    rendered = 0
    video_writer = None
    video_size = None
    if args.video_out:
        try:
            import cv2
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        except ImportError:
            print("opencv required for video output", file=sys.stderr)
            return 1

    for rec in recs:
        if args.only_fp and gt_root:
            img_path = Path(rec["frame_path"])
            if not img_path.exists(): continue
            from PIL import Image as PIM
            with PIM.open(img_path) as t:
                w, h = t.size
            cand = [img_path.parent.parent / "labels" / f"{img_path.stem}.txt",
                    gt_root / f"{img_path.stem}.txt"]
            lbl = next((p for p in cand if p.exists()), None)
            if lbl is None:
                for c in gt_root.rglob(f"{img_path.stem}.txt"):
                    lbl = c; break
            gt = _read_yolo(lbl, w, h) if lbl else []
            preds = rec.get("detections", [])
            has_fp = any(max((_iou(d["xyxy"], g["xyxy"]) for g in gt), default=0.0) < 0.5 for d in preds)
            if not has_fp:
                continue

        im = render_one(rec, gt_root)
        if im is None: continue
        out_path = out / f"{Path(rec['frame_path']).stem}.png"
        im.save(out_path)
        rendered += 1

        if args.video_out:
            import cv2
            arr = np.asarray(im)[:, :, ::-1]  # RGB→BGR
            if video_writer is None:
                video_size = (arr.shape[1], arr.shape[0])
                video_writer = cv2.VideoWriter(args.video_out, fourcc, args.fps, video_size)
            if (arr.shape[1], arr.shape[0]) == video_size:
                video_writer.write(arr)

        if args.max and rendered >= args.max:
            break

    if video_writer is not None:
        video_writer.release()
        print(f"video: {args.video_out}")
    print(f"rendered {rendered} frames → {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
