#!/usr/bin/env python3
"""
export_onnx.py — Export a YOLO checkpoint to ONNX and verify parity.

Step in the Jetson deployment pipeline (see docs/JETSON_DEPLOYMENT_READINESS.md).
Does:
  1. Load the .pt model via ultralytics
  2. Export to ONNX (frozen opset, FP32, fixed input size by default)
  3. Run N images through PyTorch and ONNX Runtime
  4. Report detection-level parity (count, IoU, score delta) so a reviewer can
     gate the artifact before passing it to TensorRT

Outputs (under --out-dir):
  * <model_stem>.onnx
  * parity_report.json     — per-image parity metrics + aggregate
  * export_meta.json       — opset, input size, ultralytics version, sha256

Usage:
    python scripts/export_onnx.py \
        --weights models/production/yolo26s_drone_v3_BEST.pt \
        --images data/extracted/frames \
        --out-dir models/production/exports/v3 \
        --imgsz 640 --opset 17 --max-images 50

The script never touches the production symlink. Promotion to Jetson is a
separate, manual step.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _iou_xyxy(a, b) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    ua = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    ub = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = ua + ub - inter
    return inter / union if union > 0 else 0.0


def _match_dets(pt_dets: list[dict], ox_dets: list[dict],
                iou_thresh: float = 0.5) -> dict:
    """Greedy 1-1 matching between two detection sets."""
    used_o = set()
    matched = []
    for i, a in enumerate(pt_dets):
        best_j, best_iou = -1, 0.0
        for j, b in enumerate(ox_dets):
            if j in used_o:
                continue
            if a["cls"] != b["cls"]:
                continue
            iou = _iou_xyxy(a["xyxy"], b["xyxy"])
            if iou > best_iou:
                best_iou, best_j = iou, j
        if best_j >= 0 and best_iou >= iou_thresh:
            used_o.add(best_j)
            matched.append({
                "iou": best_iou,
                "score_delta": abs(a["score"] - ox_dets[best_j]["score"]),
                "cls": a["cls"],
            })
    return {
        "matched": matched,
        "pt_only": len(pt_dets) - len(matched),
        "onnx_only": len(ox_dets) - len(matched),
        "pt_count": len(pt_dets),
        "onnx_count": len(ox_dets),
    }


def _normalize_yolo_result(r) -> list[dict]:
    """Ultralytics Results → list of {xyxy, score, cls}."""
    out = []
    boxes = getattr(r, "boxes", None)
    if boxes is None or boxes.xyxy is None:
        return out
    xyxy = boxes.xyxy.cpu().numpy()
    conf = boxes.conf.cpu().numpy()
    cls = boxes.cls.cpu().numpy().astype(int)
    for i in range(len(xyxy)):
        out.append({
            "xyxy": [float(v) for v in xyxy[i]],
            "score": float(conf[i]),
            "cls": int(cls[i]),
        })
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", required=True, help=".pt checkpoint")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--images", default=None,
                    help="optional folder of test images for parity check")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--max-images", type=int, default=50)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.45)
    ap.add_argument("--match-iou", type=float, default=0.5)
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    try:
        from ultralytics import YOLO
    except ImportError:
        print("ultralytics not installed", file=sys.stderr)
        return 1

    weights = Path(args.weights)
    if not weights.exists():
        print(f"weights not found: {weights}", file=sys.stderr)
        return 1

    print(f"[load] {weights}")
    model = YOLO(str(weights))

    # Export — ultralytics writes the .onnx next to the .pt by default.
    print(f"[export] imgsz={args.imgsz} opset={args.opset}")
    onnx_path = model.export(format="onnx",
                             imgsz=args.imgsz,
                             opset=args.opset,
                             dynamic=False,
                             simplify=True)
    onnx_path = Path(onnx_path)
    target = out / onnx_path.name
    if onnx_path.resolve() != target.resolve():
        target.write_bytes(onnx_path.read_bytes())
    print(f"[export] {target}")

    # Parity check
    parity = {
        "checked": 0,
        "skipped": 0,
        "matched_total": 0,
        "pt_only_total": 0,
        "onnx_only_total": 0,
        "max_iou_below_match": 0.0,
        "max_score_delta": 0.0,
        "per_image": [],
        "notes": [],
    }

    if args.images:
        try:
            import onnxruntime as ort
        except ImportError:
            parity["notes"].append("onnxruntime not installed; install with `pip install onnxruntime` to run parity")
        else:
            img_dir = Path(args.images)
            imgs = sorted(p for p in img_dir.rglob("*") if p.suffix.lower() in IMG_EXTS)[: args.max_images]
            if not imgs:
                parity["notes"].append(f"no images under {img_dir}")
            else:
                ox_model = YOLO(str(target))   # ultralytics handles ONNXRuntime under the hood
                for p in imgs:
                    try:
                        pt_res = model.predict(str(p), conf=args.conf, iou=args.iou,
                                               imgsz=args.imgsz, verbose=False)[0]
                        ox_res = ox_model.predict(str(p), conf=args.conf, iou=args.iou,
                                                  imgsz=args.imgsz, verbose=False)[0]
                    except Exception as e:
                        parity["skipped"] += 1
                        parity["notes"].append(f"{p.name}: {e}")
                        continue

                    pt_d = _normalize_yolo_result(pt_res)
                    ox_d = _normalize_yolo_result(ox_res)
                    cmp = _match_dets(pt_d, ox_d, iou_thresh=args.match_iou)

                    parity["checked"] += 1
                    parity["matched_total"] += len(cmp["matched"])
                    parity["pt_only_total"] += cmp["pt_only"]
                    parity["onnx_only_total"] += cmp["onnx_only"]
                    if cmp["matched"]:
                        parity["max_score_delta"] = max(
                            parity["max_score_delta"],
                            max(m["score_delta"] for m in cmp["matched"]),
                        )
                    parity["per_image"].append({"image": str(p), **cmp})

    # Aggregate verdict (advisory — final gate is a human review).
    verdict = {
        "verdict": None,
        "rule": "matched/(matched+pt_only+onnx_only) >= 0.95 and max_score_delta <= 0.05",
    }
    denom = parity["matched_total"] + parity["pt_only_total"] + parity["onnx_only_total"]
    if parity["checked"] > 0 and denom > 0:
        match_rate = parity["matched_total"] / denom
        verdict["match_rate"] = round(match_rate, 4)
        verdict["max_score_delta"] = round(parity["max_score_delta"], 4)
        verdict["verdict"] = "PASS" if (match_rate >= 0.95
                                        and parity["max_score_delta"] <= 0.05) else "REVIEW"
    else:
        verdict["verdict"] = "NO_PARITY_RUN"
    parity["verdict"] = verdict

    (out / "parity_report.json").write_text(json.dumps(parity, indent=2))

    meta = {
        "exported_at": int(time.time()),
        "weights_path": str(weights),
        "weights_sha256": sha256_of(weights),
        "onnx_path": str(target),
        "onnx_sha256": sha256_of(target),
        "imgsz": args.imgsz,
        "opset": args.opset,
        "conf": args.conf,
        "iou": args.iou,
    }
    (out / "export_meta.json").write_text(json.dumps(meta, indent=2))

    print(f"[parity] checked={parity['checked']} verdict={verdict['verdict']}")
    print(f"[done] {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
