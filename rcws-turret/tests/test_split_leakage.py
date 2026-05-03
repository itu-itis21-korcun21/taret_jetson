"""Leakage assertions for generate_split.py.

The pipeline contract (configs/split_policy.yaml) is that frames sharing a
`video_id` MUST land in the same split, and the same for `cluster_id`.
This test synthesizes a manifest where every group contains multiple frames
and checks that the produced splits do not split any group across buckets.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from .conftest import write_jsonl


def _make_manifest(tmp_path: Path) -> Path:
    """Synthesize a manifest where leakage would be possible without grouping.

    Layout:
      - 2 sources (src_a, src_b)
      - 10 videos per source, 8 frames per video → 160 frames total
      - 5 dedup clusters of 4 frames each in src_a (no video_id) → 20 frames
      Total = 180 frames, 25 groups.
    """
    records = []
    for src in ("src_a", "src_b"):
        for v in range(10):
            vid = f"{src}_video_{v:02d}"
            for f in range(8):
                records.append({
                    "path": f"frames/{vid}/{f:03d}.jpg",
                    "label_path": f"labels/{vid}/{f:03d}.txt",
                    "source_dataset": src,
                    "video_id": vid,
                    "classes": [f % 4],
                })
    # cluster-only group (no video_id)
    for c in range(5):
        cid = 1000 + c
        for f in range(4):
            records.append({
                "path": f"frames/cluster_{cid}/{f:03d}.jpg",
                "label_path": f"labels/cluster_{cid}/{f:03d}.txt",
                "source_dataset": "src_a",
                "cluster_id": cid,
                "classes": [0],
            })

    manifest = tmp_path / "manifest.jsonl"
    write_jsonl(manifest, records)
    return manifest


def _read_split_paths(out_dir: Path) -> dict[str, list[str]]:
    return {
        name: (out_dir / f"{name}.txt").read_text().strip().splitlines()
        for name in ("train", "val", "test")
    }


def _group_of(path: str) -> str:
    """Recover the group key from the synthetic path layout."""
    parts = path.split("/")
    # frames/<group>/<n>.jpg
    return parts[1]


def test_split_runs_and_writes_files(tmp_path, runner):
    manifest = _make_manifest(tmp_path)
    out = tmp_path / "splits"
    res = runner("generate_split.py",
                 "--manifest", str(manifest),
                 "--out-dir", str(out),
                 "--version", "test")
    assert res.returncode == 0, res.stderr or res.stdout
    for name in ("train.txt", "val.txt", "test.txt", "split_vtest.json", "split_metadata.json"):
        assert (out / name).exists(), f"missing output: {name}"


def test_no_video_or_cluster_leakage(tmp_path, runner):
    manifest = _make_manifest(tmp_path)
    out = tmp_path / "splits"
    res = runner("generate_split.py",
                 "--manifest", str(manifest),
                 "--out-dir", str(out),
                 "--version", "test")
    assert res.returncode == 0, res.stderr or res.stdout

    splits = _read_split_paths(out)

    group_to_split: dict[str, str] = {}
    for split_name, paths in splits.items():
        for p in paths:
            if not p:
                continue
            g = _group_of(p)
            prev = group_to_split.get(g)
            if prev is not None and prev != split_name:
                pytest.fail(
                    f"Leakage: group '{g}' appears in both '{prev}' and '{split_name}'"
                )
            group_to_split[g] = split_name


def test_split_is_deterministic(tmp_path, runner):
    """Same seed → identical splits across runs."""
    manifest = _make_manifest(tmp_path)
    out_a = tmp_path / "splits_a"
    out_b = tmp_path / "splits_b"
    for out in (out_a, out_b):
        res = runner("generate_split.py",
                     "--manifest", str(manifest),
                     "--out-dir", str(out),
                     "--version", "test",
                     "--seed", "42")
        assert res.returncode == 0, res.stderr or res.stdout

    a = _read_split_paths(out_a)
    b = _read_split_paths(out_b)
    assert a == b, "Same seed produced different splits"


def test_total_count_preserved(tmp_path, runner):
    manifest = _make_manifest(tmp_path)
    out = tmp_path / "splits"
    res = runner("generate_split.py",
                 "--manifest", str(manifest),
                 "--out-dir", str(out),
                 "--version", "test")
    assert res.returncode == 0, res.stderr or res.stdout

    meta = json.loads((out / "split_metadata.json").read_text())
    total = sum(meta["per_split_counts"].values())
    n_records = sum(1 for _ in manifest.read_text().splitlines() if _.strip())
    assert total == n_records, f"split total {total} != manifest {n_records}"
