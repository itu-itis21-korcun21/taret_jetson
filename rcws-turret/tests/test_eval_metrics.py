"""Behavioral tests for eval_metrics.py.

Synthesizes small images + YOLO labels + a detection JSONL with known TP/FP/FN
and asserts the AP / P / R / F1 / confusion matrix come out right.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image


def _save_blank(path: Path, w: int = 256, h: int = 256) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((np.ones((h, w, 3), dtype=np.uint8) * 200)).save(path)


def _yolo_line(cls: int, x1: float, y1: float, x2: float, y2: float, w: int, h: int) -> str:
    cx = (x1 + x2) / 2 / w; cy = (y1 + y2) / 2 / h
    bw = (x2 - x1) / w; bh = (y2 - y1) / h
    return f"{cls} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}"


def _make_dataset(tmp_path: Path):
    """Three images:
    img1: GT drone box (centered) — pred drone correct (TP)
    img2: GT bird   box (top-left) — pred drone (FP for drone class, FN for bird)
    img3: no GT   — pred drone (FP background)
    """
    images = tmp_path / "images"
    labels = tmp_path / "labels"
    W, H = 256, 256
    files = []
    for stem, gt_lines in [
        ("img1", [_yolo_line(0, 80, 80, 180, 180, W, H)]),
        ("img2", [_yolo_line(1, 20, 20, 100, 100, W, H)]),
        ("img3", []),
    ]:
        ip = images / f"{stem}.jpg"
        lp = labels / f"{stem}.txt"
        _save_blank(ip, W, H)
        lp.parent.mkdir(parents=True, exist_ok=True)
        lp.write_text("\n".join(gt_lines))
        files.append(str(ip))

    detections = [
        {"frame_path": files[0], "frame_index": 0, "frame_shape": [H, W],
         "detections": [{"xyxy": [82, 82, 178, 178], "score": 0.9, "cls": 0, "cls_name": "drone"}]},
        {"frame_path": files[1], "frame_index": 0, "frame_shape": [H, W],
         "detections": [{"xyxy": [22, 22, 98, 98], "score": 0.8, "cls": 0, "cls_name": "drone"}]},
        {"frame_path": files[2], "frame_index": 0, "frame_shape": [H, W],
         "detections": [{"xyxy": [10, 10, 60, 60], "score": 0.7, "cls": 0, "cls_name": "drone"}]},
    ]
    det_path = tmp_path / "detections.jsonl"
    det_path.write_text("\n".join(json.dumps(d) for d in detections))
    return tmp_path, det_path


def test_eval_runs_and_writes_outputs(tmp_path, runner):
    root, det = _make_dataset(tmp_path)
    out = tmp_path / "report"
    res = runner("eval_metrics.py",
                 "--detections", str(det),
                 "--labels-root", str(root),
                 "--out-dir", str(out),
                 "--classes", "drone,bird")
    assert res.returncode == 0, res.stderr or res.stdout
    for fn in ("metrics.json", "confusion_matrix.json", "eval_log.txt"):
        assert (out / fn).exists()


def test_per_class_tp_fp_fn(tmp_path, runner):
    root, det = _make_dataset(tmp_path)
    out = tmp_path / "report"
    runner("eval_metrics.py",
           "--detections", str(det),
           "--labels-root", str(root),
           "--out-dir", str(out),
           "--classes", "drone,bird")
    m = json.loads((out / "metrics.json").read_text())
    drone = m["per_class"]["drone"]
    bird = m["per_class"]["bird"]
    # img1 TP for drone; img2 + img3 false positives for drone
    assert drone["tp"] == 1
    assert drone["fp"] == 2
    # bird has 1 GT, 0 predictions → 1 FN
    assert bird["n_gt"] == 1
    assert bird["fn"] == 1
    # drone precision = 1/3, recall = 1/1
    assert abs(drone["precision"] - 1/3) < 1e-3
    assert drone["recall"] == 1.0


def test_confusion_matrix_records_bird_to_drone(tmp_path, runner):
    """img2: GT bird, pred drone (overlapping). Confusion matrix [bird, drone] should be ≥1."""
    root, det = _make_dataset(tmp_path)
    out = tmp_path / "report"
    runner("eval_metrics.py",
           "--detections", str(det),
           "--labels-root", str(root),
           "--out-dir", str(out),
           "--classes", "drone,bird")
    cm = json.loads((out / "confusion_matrix.json").read_text())
    classes = cm["classes"]  # ['drone','bird','__background__']
    bird_i = classes.index("bird"); drone_i = classes.index("drone")
    bg_i = classes.index("__background__")
    matrix = cm["matrix"]
    # img2 records GT=bird → pred=drone
    assert matrix[bird_i][drone_i] >= 1
    # img3 records background FP → pred=drone
    assert matrix[bg_i][drone_i] >= 1


def test_slice_no_targets_present(tmp_path, runner):
    root, det = _make_dataset(tmp_path)
    out = tmp_path / "report"
    runner("eval_metrics.py",
           "--detections", str(det),
           "--labels-root", str(root),
           "--out-dir", str(out),
           "--classes", "drone,bird")
    m = json.loads((out / "metrics.json").read_text())
    assert "no_targets" in m["slices"]
    assert m["slices"]["no_targets"]["n_images"] == 1
