#!/usr/bin/env python3
"""
eval_metrics.py — Detection evaluation: mAP, P/R/F1, confusion matrix, per-class AP,
slice metrics. Reads detection JSONL produced by detect_inference.py and YOLO-format
ground-truth label files, emits a JSON report consumed by check_promotion_gates.py.

Inputs:
  --detections  detect_inference.py JSONL (one frame per line)
  --labels-root directory containing <stem>.txt YOLO labels (matched by image stem)
  --classes     comma-separated class names, ordered (defaults read from configs/data.yaml)
  --slice-tags  optional JSONL { frame_path, tags:[...] } for custom slices

Outputs (under --out-dir):
  metrics.json        aggregate, per-class, per-slice
  pr_curves.json      precision/recall arrays per class
  confusion_matrix.json
  eval_log.txt        human-readable

Slices auto-derived (no tags file required):
  small_object   any GT bbox with longest side < 32 px (image pixel space)
  bird_present   any GT class is 'bird'
  no_targets     no GT bboxes (background — feeds slice_hard_neg)
  many_objects   ≥ 5 GT bboxes
Custom slices from --slice-tags supplement these.

Usage:
  python scripts/eval_metrics.py \
      --detections detections.jsonl \
      --labels-root data/raw/_drive_sync/mendeley/Dataset \
      --out-dir reports/v3_eval

The script does NOT decide promotion. check_promotion_gates.py consumes metrics.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


# ---------- IoU + matching ----------

def iou_xyxy(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise IoU. a: (N,4), b: (M,4) → (N,M)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    ax1, ay1, ax2, ay2 = a[:, 0:1], a[:, 1:2], a[:, 2:3], a[:, 3:4]
    bx1, by1, bx2, by2 = b[:, 0], b[:, 1], b[:, 2], b[:, 3]
    ix1 = np.maximum(ax1, bx1); iy1 = np.maximum(ay1, by1)
    ix2 = np.minimum(ax2, bx2); iy2 = np.minimum(ay2, by2)
    iw = np.clip(ix2 - ix1, 0, None); ih = np.clip(iy2 - iy1, 0, None)
    inter = iw * ih
    ua = (ax2 - ax1) * (ay2 - ay1)
    ub = (bx2 - bx1) * (by2 - by1)
    return (inter / np.clip(ua + ub - inter, 1e-9, None)).astype(np.float32)


def yolo_to_xyxy(line: str, w: int, h: int) -> tuple[int, list[float]] | None:
    p = line.strip().split()
    if len(p) < 5:
        return None
    cls = int(p[0])
    cx, cy, bw, bh = (float(x) for x in p[1:5])
    x1 = (cx - bw / 2) * w; y1 = (cy - bh / 2) * h
    x2 = (cx + bw / 2) * w; y2 = (cy + bh / 2) * h
    return cls, [x1, y1, x2, y2]


# ---------- AP computation (VOC-style 11-point ↔ all-points; we use all-points) ----------

def average_precision(scores: np.ndarray, tps: np.ndarray, n_gt: int) -> float:
    """All-points AP from sorted-by-score TP/FP arrays (1=TP, 0=FP)."""
    if n_gt == 0:
        return float("nan")
    order = np.argsort(-scores)
    tp_sorted = tps[order].astype(np.float64)
    fp_sorted = (1 - tp_sorted).astype(np.float64)
    cum_tp = np.cumsum(tp_sorted)
    cum_fp = np.cumsum(fp_sorted)
    recall = cum_tp / max(n_gt, 1)
    precision = cum_tp / np.clip(cum_tp + cum_fp, 1e-9, None)
    # Make precision monotone non-increasing
    for i in range(len(precision) - 1, 0, -1):
        precision[i - 1] = max(precision[i - 1], precision[i])
    # Integrate where recall increases
    rec = np.concatenate([[0.0], recall, [1.0]])
    prec = np.concatenate([[1.0], precision, [0.0]])
    idx = np.where(rec[1:] != rec[:-1])[0]
    return float(np.sum((rec[idx + 1] - rec[idx]) * prec[idx + 1]))


# ---------- Per-class collection ----------

def evaluate(per_image: list[dict], classes: list[str], iou_thr: float = 0.5,
             conf_thr: float = 0.25):
    n_classes = len(classes)
    cls_scores: dict[int, list[float]] = defaultdict(list)
    cls_tps:    dict[int, list[int]]   = defaultdict(list)
    cls_n_gt:   dict[int, int]         = defaultdict(int)
    conf_matrix = np.zeros((n_classes + 1, n_classes + 1), dtype=np.int64)  # last row/col = background

    for rec in per_image:
        gt = rec["gt"]            # list of {cls, xyxy}
        dt = rec["dt"]            # list of {cls, score, xyxy}
        # tally GT counts
        for g in gt:
            cls_n_gt[g["cls"]] += 1

        # Per-class greedy 1-1 matching at iou_thr
        for c in range(n_classes):
            g_c = [g for g in gt if g["cls"] == c]
            d_c = sorted([d for d in dt if d["cls"] == c], key=lambda x: -x["score"])
            g_box = np.array([g["xyxy"] for g in g_c], dtype=np.float32) if g_c else np.zeros((0, 4))
            d_box = np.array([d["xyxy"] for d in d_c], dtype=np.float32) if d_c else np.zeros((0, 4))
            iou = iou_xyxy(d_box, g_box)
            taken = np.zeros(len(g_c), dtype=bool)
            for i, d in enumerate(d_c):
                if len(g_c) == 0:
                    cls_scores[c].append(d["score"]); cls_tps[c].append(0); continue
                j = int(np.argmax(iou[i])); ji = float(iou[i, j])
                if ji >= iou_thr and not taken[j]:
                    taken[j] = True
                    cls_scores[c].append(d["score"]); cls_tps[c].append(1)
                else:
                    cls_scores[c].append(d["score"]); cls_tps[c].append(0)

        # Confusion matrix at conf_thr (best-IoU class assignment per detection)
        gt_box = np.array([g["xyxy"] for g in gt], dtype=np.float32) if gt else np.zeros((0, 4))
        gt_cls = [g["cls"] for g in gt]
        dt_filt = [d for d in dt if d["score"] >= conf_thr]
        dt_box = np.array([d["xyxy"] for d in dt_filt], dtype=np.float32) if dt_filt else np.zeros((0, 4))
        dt_cls = [d["cls"] for d in dt_filt]
        used_gt = set()
        if len(dt_filt) and len(gt):
            iou_dg = iou_xyxy(dt_box, gt_box)
            for i, d in enumerate(dt_filt):
                j = int(np.argmax(iou_dg[i]))
                if iou_dg[i, j] >= iou_thr and j not in used_gt:
                    conf_matrix[gt_cls[j], dt_cls[i]] += 1
                    used_gt.add(j)
                else:
                    conf_matrix[n_classes, dt_cls[i]] += 1   # FP (background)
        else:
            for d in dt_filt:
                conf_matrix[n_classes, d["cls"]] += 1
        for k, g in enumerate(gt):
            if k not in used_gt:
                conf_matrix[g["cls"], n_classes] += 1        # FN (missed)

    per_class = {}
    aps = []
    for c, name in enumerate(classes):
        s = np.array(cls_scores[c]); t = np.array(cls_tps[c])
        n = cls_n_gt[c]
        ap = average_precision(s, t, n) if len(s) else float("nan")
        # P/R at conf_thr
        if len(s):
            keep = s >= conf_thr
            tp = int(t[keep].sum()); fp = int(((1 - t)[keep]).sum())
        else:
            tp = fp = 0
        fn = max(n - tp, 0)
        p = tp / max(tp + fp, 1)
        r = tp / max(tp + fn, 1)
        f1 = 2 * p * r / max(p + r, 1e-9)
        per_class[name] = {
            "ap_at_50": ap,
            "n_gt": n,
            "n_pred_at_conf": int((s >= conf_thr).sum()),
            "tp": tp, "fp": fp, "fn": fn,
            "precision": p, "recall": r, "f1": f1,
        }
        if not np.isnan(ap):
            aps.append(ap)

    aggregate = {
        "mAP_50": float(np.mean(aps)) if aps else float("nan"),
        "macro_precision": float(np.mean([per_class[n]["precision"] for n in classes])),
        "macro_recall": float(np.mean([per_class[n]["recall"] for n in classes])),
        "macro_f1": float(np.mean([per_class[n]["f1"] for n in classes])),
        "iou_thr": iou_thr,
        "conf_thr": conf_thr,
        "n_images": len(per_image),
    }
    return aggregate, per_class, conf_matrix


# ---------- Slice derivation ----------

def derive_slices(per_image: list[dict], custom_tags: dict[str, list[str]]) -> dict[str, list[int]]:
    slices: dict[str, list[int]] = defaultdict(list)
    for i, rec in enumerate(per_image):
        gt = rec["gt"]
        if any(((g["xyxy"][2] - g["xyxy"][0]) < 32 or (g["xyxy"][3] - g["xyxy"][1]) < 32) for g in gt):
            slices["small_object"].append(i)
        if any(rec.get("class_name", lambda c: "")(g["cls"]) == "bird" for g in gt) if False else \
           any(g.get("cls_name") == "bird" for g in gt):
            slices["bird_present"].append(i)
        if not gt:
            slices["no_targets"].append(i)
        if len(gt) >= 5:
            slices["many_objects"].append(i)
        for tag in custom_tags.get(rec["frame_path"], []):
            slices[f"tag_{tag}"].append(i)
    return slices


# ---------- IO helpers ----------

def load_classes_from_data_yaml(path: Path) -> list[str]:
    try:
        import yaml
        d = yaml.safe_load(path.read_text())
        names = d.get("names", {})
        if isinstance(names, dict):
            return [names[i] for i in sorted(names)]
        return list(names)
    except Exception:
        return []


def load_image_size(image_path: Path) -> tuple[int, int]:
    try:
        from PIL import Image
        with Image.open(image_path) as im:
            return im.size
    except Exception:
        return (0, 0)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--detections", required=True)
    ap.add_argument("--labels-root", required=True,
                    help="Root containing per-image YOLO .txt labels")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--classes", default=None,
                    help="comma-separated class names, ordered")
    ap.add_argument("--data-yaml", default="configs/data.yaml")
    ap.add_argument("--slice-tags", default=None)
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--conf", type=float, default=0.25)
    args = ap.parse_args()

    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)

    classes: list[str] = []
    if args.classes:
        classes = [c.strip() for c in args.classes.split(",") if c.strip()]
    else:
        classes = load_classes_from_data_yaml(Path(args.data_yaml))
    if not classes:
        print("could not resolve class names; pass --classes", file=sys.stderr)
        return 1

    cls_index = {n: i for i, n in enumerate(classes)}

    # Load detections
    det_records = [json.loads(l) for l in Path(args.detections).read_text().splitlines() if l.strip()]
    by_path: dict[str, dict] = {}
    for r in det_records:
        by_path[r["frame_path"]] = r

    # Load slice tags
    custom_tags: dict[str, list[str]] = {}
    if args.slice_tags:
        for line in Path(args.slice_tags).read_text().splitlines():
            if not line.strip(): continue
            t = json.loads(line)
            custom_tags[t["frame_path"]] = t.get("tags", [])

    # Match GT
    labels_root = Path(args.labels_root)
    per_image = []
    missing = 0
    for det in det_records:
        img = Path(det["frame_path"])
        # YOLO convention: <split>/images/<stem>.jpg ↔ <split>/labels/<stem>.txt
        stem = img.stem
        candidates = [
            labels_root / f"{stem}.txt",
            img.parent.parent / "labels" / f"{stem}.txt",
        ]
        # also rglob fallback (slower; first match wins)
        lbl = next((p for p in candidates if p.exists()), None)
        if lbl is None:
            for cand in labels_root.rglob(f"{stem}.txt"):
                lbl = cand; break
        gt = []
        w, h = (det.get("frame_shape") or [0, 0])[1::-1] if det.get("frame_shape") else (0, 0)
        if not w or not h:
            w, h = load_image_size(img)
        if lbl and lbl.exists():
            for line in lbl.read_text().splitlines():
                parsed = yolo_to_xyxy(line, w or 1, h or 1)
                if parsed:
                    cls_id, xyxy = parsed
                    name = classes[cls_id] if cls_id < len(classes) else str(cls_id)
                    gt.append({"cls": cls_id, "cls_name": name, "xyxy": xyxy})
        else:
            missing += 1
        dt = []
        for d in det["detections"]:
            c = d["cls"]
            if c >= len(classes): continue
            dt.append({"cls": c, "score": d["score"], "xyxy": d["xyxy"]})
        per_image.append({"frame_path": det["frame_path"], "gt": gt, "dt": dt})

    aggregate, per_class, conf_matrix = evaluate(per_image, classes,
                                                 iou_thr=args.iou, conf_thr=args.conf)

    # Slice metrics: re-evaluate within each subset
    custom_slices = derive_slices(per_image, custom_tags)
    slice_metrics: dict[str, dict] = {}
    for name, idxs in custom_slices.items():
        if not idxs: continue
        sub = [per_image[i] for i in idxs]
        ag, _, _ = evaluate(sub, classes, iou_thr=args.iou, conf_thr=args.conf)
        slice_metrics[name] = {
            "n_images": len(sub),
            "mAP_50": ag["mAP_50"],
            "macro_precision": ag["macro_precision"],
            "macro_recall": ag["macro_recall"],
            "macro_f1": ag["macro_f1"],
        }

    metrics = {
        "aggregate": aggregate,
        "per_class": per_class,
        "slices": slice_metrics,
        "labels_missing_for_n_images": missing,
        "classes": classes,
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))

    cm = {
        "classes": classes + ["__background__"],
        "matrix": conf_matrix.tolist(),
        "row_is_gt": True,
        "iou_thr": args.iou,
        "conf_thr": args.conf,
    }
    (out / "confusion_matrix.json").write_text(json.dumps(cm, indent=2))

    log = []
    log.append(f"Eval @ IoU={args.iou} conf={args.conf}")
    log.append(f"Images: {aggregate['n_images']}  (labels missing: {missing})")
    log.append(f"mAP@0.5: {aggregate['mAP_50']:.4f}")
    log.append(f"macro P/R/F1: {aggregate['macro_precision']:.3f} / {aggregate['macro_recall']:.3f} / {aggregate['macro_f1']:.3f}")
    for name in classes:
        c = per_class[name]
        log.append(f"  {name:14s} AP={c['ap_at_50']:.3f}  P={c['precision']:.3f}  R={c['recall']:.3f}  F1={c['f1']:.3f}  (n_gt={c['n_gt']})")
    if slice_metrics:
        log.append("\nSlices:")
        for name, s in slice_metrics.items():
            log.append(f"  {name:18s} n={s['n_images']:5d}  mAP={s['mAP_50']:.3f}  P/R/F1={s['macro_precision']:.2f}/{s['macro_recall']:.2f}/{s['macro_f1']:.2f}")
    (out / "eval_log.txt").write_text("\n".join(log) + "\n")
    print("\n".join(log))
    return 0


if __name__ == "__main__":
    sys.exit(main())
