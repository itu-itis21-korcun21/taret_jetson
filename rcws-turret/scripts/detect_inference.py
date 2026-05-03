#!/usr/bin/env python3
"""
detect_inference.py — Clean detection-only inference adapter.

Loads a YOLO model (.pt or .onnx) and emits a stable JSON contract per frame.
This is the OUTPUT BOUNDARY of the v0.1 detection pipeline. Anything
downstream (tracking, selection, lock behavior, UI) lives outside this repo
in `runtime/` and consumes this JSONL.

The script does NOT:
  * track detections across frames
  * persist any "lock" or selection
  * decide which detection to act on
  * communicate with any actuator, controller, or runtime

Usage:
    python scripts/detect_inference.py \
        --model models/production/current \
        --source path/to/image_or_dir_or_video \
        --out detections.jsonl \
        --imgsz 640 --conf 0.25 --iou 0.45

Output (JSONL, one line per frame):
    {
      "frame_path": "...",
      "frame_index": 0,
      "frame_shape": [H, W],
      "model": "models/production/current",
      "model_sha256": "...",
      "imgsz": 640,
      "conf_thres": 0.25,
      "iou_thres": 0.45,
      "ts_ms": 1714330000123,
      "detections": [
        {"xyxy": [x1, y1, x2, y2], "score": 0.83, "cls": 0, "cls_name": "drone"}
      ]
    }
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
VID_EXTS = {".mp4", ".mkv", ".webm", ".mov", ".avi"}


def sha256_of(path: Path) -> str:
    if not path.exists() or path.is_dir():
        return ""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _resolve_model_path(model_arg: str) -> Path:
    """Accept either a direct file path or models/production/current symlink."""
    p = Path(model_arg)
    if p.is_dir():
        for name in ("best.pt", "current.pt", "current.onnx"):
            cand = p / name
            if cand.exists():
                return cand
        # fallback: any .pt/.onnx in the dir
        for ext in (".onnx", ".pt"):
            for cand in p.glob(f"*{ext}"):
                return cand
        raise SystemExit(f"No .pt or .onnx found under {p}")
    if not p.exists():
        raise SystemExit(f"Model not found: {p}")
    return p


def _normalize(result, names: dict[int, str]) -> list[dict]:
    out = []
    boxes = getattr(result, "boxes", None)
    if boxes is None or boxes.xyxy is None:
        return out
    xyxy = boxes.xyxy.cpu().numpy()
    conf = boxes.conf.cpu().numpy()
    cls = boxes.cls.cpu().numpy().astype(int)
    for i in range(len(xyxy)):
        c = int(cls[i])
        out.append({
            "xyxy": [float(v) for v in xyxy[i]],
            "score": float(conf[i]),
            "cls": c,
            "cls_name": names.get(c, str(c)),
        })
    return out


def _iter_sources(src: Path) -> list[tuple[str, str]]:
    """Return [(kind, path)] where kind ∈ {'image','video','dir-image'}."""
    if src.is_file():
        ext = src.suffix.lower()
        if ext in IMG_EXTS:
            return [("image", str(src))]
        if ext in VID_EXTS:
            return [("video", str(src))]
        raise SystemExit(f"Unsupported file: {src}")
    if src.is_dir():
        return [("image", str(p)) for p in sorted(src.rglob("*")) if p.suffix.lower() in IMG_EXTS]
    raise SystemExit(f"Source not found: {src}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True,
                    help="Path to .pt or .onnx, or a directory containing one")
    ap.add_argument("--source", required=True,
                    help="Image, directory of images, or video file")
    ap.add_argument("--out", required=True, help="Output JSONL path")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.45)
    ap.add_argument("--max-frames", type=int, default=0,
                    help="Hard cap on frames processed (0 = no cap)")
    args = ap.parse_args()

    try:
        from ultralytics import YOLO
    except ImportError:
        print("ultralytics not installed", file=sys.stderr)
        return 1

    # Determinism: seed before model load
    try:
        import torch, random, os
        seed = int(os.environ.get("RCWS_SEED", "42"))
        torch.manual_seed(seed)
        random.seed(seed)
    except ImportError:
        pass

    model_path = _resolve_model_path(args.model)
    print(f"[load] {model_path}")
    model = YOLO(str(model_path))
    names = getattr(model, "names", {}) or {}

    src = Path(args.source)
    sources = _iter_sources(src)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    model_sha = sha256_of(model_path)

    with out_path.open("w", encoding="utf-8") as f:
        for kind, path in sources:
            if kind == "image":
                res = model.predict(path, imgsz=args.imgsz,
                                    conf=args.conf, iou=args.iou, verbose=False)[0]
                rec = {
                    "schema_version": "0.1",
                    "frame_path": path,
                    "frame_index": 0,
                    "frame_shape": list(res.orig_shape) if hasattr(res, "orig_shape") else None,
                    "model": str(model_path),
                    "model_sha256": model_sha,
                    "imgsz": args.imgsz,
                    "conf_thres": args.conf,
                    "iou_thres": args.iou,
                    "ts_ms": int(time.time() * 1000),
                    "detections": _normalize(res, names),
                }
                f.write(json.dumps(rec) + "\n")
                written += 1
                if args.max_frames and written >= args.max_frames:
                    break
            elif kind == "video":
                # Stream frames via ultralytics' built-in video iterator.
                stream = model.predict(path, imgsz=args.imgsz, conf=args.conf,
                                       iou=args.iou, stream=True, verbose=False)
                for idx, res in enumerate(stream):
                    rec = {
                        "schema_version": "0.1",
                        "frame_path": path,
                        "frame_index": idx,
                        "frame_shape": list(res.orig_shape) if hasattr(res, "orig_shape") else None,
                        "model": str(model_path),
                        "model_sha256": model_sha,
                        "imgsz": args.imgsz,
                        "conf_thres": args.conf,
                        "iou_thres": args.iou,
                        "ts_ms": int(time.time() * 1000),
                        "detections": _normalize(res, names),
                    }
                    f.write(json.dumps(rec) + "\n")
                    written += 1
                    if args.max_frames and written >= args.max_frames:
                        break

    print(f"[done] {written} frames → {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
