"""Behavioral test for dedup_pipeline.py.

We synthesize a small image set with 5 distinct base images and 3 near-duplicates
of each (15 dups + 5 originals = 20 images), then assert that pHash clustering
collapses each near-duplicate group into a single cluster.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import pytest
from PIL import Image


def _save_image(path: Path, base: np.ndarray, jitter: int = 0,
                rng: random.Random | None = None) -> None:
    arr = base.copy()
    if jitter > 0:
        # Tiny pixel noise — should not move pHash beyond the default hamming=4.
        rng = rng or random.Random(0)
        for _ in range(jitter):
            y = rng.randrange(arr.shape[0])
            x = rng.randrange(arr.shape[1])
            arr[y, x] = (arr[y, x].astype(int) + rng.randrange(-8, 9)).clip(0, 255).astype(np.uint8)
    Image.fromarray(arr).save(path, format="JPEG", quality=92)


def _make_corpus(root: Path, n_groups: int = 5, dups_per_group: int = 3) -> int:
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    py_rng = random.Random(42)
    total = 0
    for g in range(n_groups):
        # Distinct base = a smooth gradient + per-group color tint, 256x256.
        yy, xx = np.mgrid[0:256, 0:256].astype(np.float32)
        tint = (g * 47) % 255
        base = np.stack([
            (xx + tint) % 256,
            (yy + tint * 2) % 256,
            ((xx + yy) / 2 + tint * 3) % 256,
        ], axis=-1).astype(np.uint8)
        _save_image(root / f"g{g}_orig.jpg", base, jitter=0)
        total += 1
        for d in range(dups_per_group):
            _save_image(root / f"g{g}_dup{d}.jpg", base, jitter=8, rng=py_rng)
            total += 1
    return total


def test_dedup_collapses_near_duplicates(tmp_path, runner):
    corpus = tmp_path / "imgs"
    n_total = _make_corpus(corpus, n_groups=5, dups_per_group=3)
    out = tmp_path / "dedup_out"

    res = runner("dedup_pipeline.py",
                 str(corpus),
                 "--out-dir", str(out),
                 "--phash-hamming", "8")
    assert res.returncode == 0, res.stderr or res.stdout

    report = json.loads((out / "dedup_report.json").read_text())
    assert report["input_count"] == n_total
    # 5 cluster reps expected; allow some slack for hashing edge cases.
    assert 5 <= report["kept_count"] <= 7, report
    # Most of the 20 images are duplicates → at least 13 collapsed.
    assert report["duplicate_count"] >= 13, report


def test_dedup_manifest_has_cluster_ids(tmp_path, runner):
    corpus = tmp_path / "imgs"
    _make_corpus(corpus)
    out = tmp_path / "dedup_out"

    res = runner("dedup_pipeline.py",
                 str(corpus),
                 "--out-dir", str(out),
                 "--phash-hamming", "8")
    assert res.returncode == 0, res.stderr or res.stdout

    lines = [json.loads(l) for l in (out / "kept_manifest.jsonl").read_text().splitlines() if l.strip()]
    assert lines, "kept_manifest.jsonl is empty"
    for rec in lines:
        assert "cluster_id" in rec
        assert "is_kept" in rec
        assert "phash" in rec
    # Exactly one is_kept=True per cluster_id.
    by_cluster: dict[int, int] = {}
    for rec in lines:
        if rec["is_kept"]:
            by_cluster[rec["cluster_id"]] = by_cluster.get(rec["cluster_id"], 0) + 1
    assert all(v == 1 for v in by_cluster.values()), by_cluster
