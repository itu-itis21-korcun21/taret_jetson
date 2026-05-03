#!/usr/bin/env python3
"""
dedup_pipeline.py — Two-stage dedup: pHash (fast) + optional CLIP (semantic).

Stage 1 (default, CPU-only, fast):
  * 64-bit perceptual hash per image
  * Cluster by Hamming distance <= threshold (default 4)
  * Keep highest-resolution image per cluster; tag cluster_id for split integrity

Stage 2 (--clip, optional, GPU recommended):
  * CLIP ViT-B/16 embeddings
  * FAISS index, cosine similarity > 0.92 → near-duplicate
  * Merges pHash clusters that CLIP also deems duplicates

Usage:
    python dedup_pipeline.py <images_root> \
        [--out-dir data/dedup] \
        [--phash-hamming 4] \
        [--clip] [--clip-sim 0.92]

Writes:
    data/dedup/phash_index.pkl
    data/dedup/dedup_report.json
    data/dedup/kept_manifest.jsonl     # one line per kept image with cluster_id
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

from PIL import Image
import imagehash

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def compute_phashes(image_paths: list[Path]) -> list[tuple[Path, imagehash.ImageHash, tuple[int, int]]]:
    out = []
    for i, p in enumerate(image_paths):
        if i % 500 == 0:
            print(f"  phash {i}/{len(image_paths)}")
        try:
            with Image.open(p) as im:
                im = im.convert("RGB")
                size = im.size
                ph = imagehash.phash(im, hash_size=8)
            out.append((p, ph, size))
        except Exception as e:
            print(f"  SKIP {p.name}: {e}", file=sys.stderr)
    return out


def cluster_phash(items, hamming_thresh: int) -> dict[int, list[int]]:
    """Greedy clustering by pHash hamming distance."""
    clusters: dict[int, list[int]] = {}
    assigned = [-1] * len(items)
    next_id = 0
    for i, (_, ph_i, _) in enumerate(items):
        if assigned[i] != -1:
            continue
        assigned[i] = next_id
        clusters[next_id] = [i]
        for j in range(i + 1, len(items)):
            if assigned[j] != -1:
                continue
            if (ph_i - items[j][1]) <= hamming_thresh:
                assigned[j] = next_id
                clusters[next_id].append(j)
        next_id += 1
    return clusters


def refine_with_clip(items, clusters, sim_thresh: float) -> dict[int, list[int]]:
    """Merge pHash clusters that CLIP also finds similar. Optional pass."""
    try:
        import torch
        from transformers import CLIPModel, CLIPProcessor
        import numpy as np
    except ImportError:
        print("CLIP refinement requires torch + transformers. Install or drop --clip.",
              file=sys.stderr)
        return clusters

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch16").to(device).eval()
    proc = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch16")

    # One representative per cluster.
    reps = []
    rep_paths = []
    for cid, idxs in clusters.items():
        # pick highest-res
        best = max(idxs, key=lambda k: items[k][2][0] * items[k][2][1])
        rep_paths.append((cid, items[best][0]))

    embs = []
    batch = 16
    for s in range(0, len(rep_paths), batch):
        chunk = rep_paths[s:s + batch]
        images = [Image.open(p).convert("RGB") for _, p in chunk]
        with torch.no_grad():
            inputs = proc(images=images, return_tensors="pt").to(device)
            feats = model.get_image_features(**inputs)
            feats = feats / feats.norm(dim=-1, keepdim=True)
        embs.append(feats.cpu().numpy())
    import numpy as np
    embs = np.concatenate(embs, axis=0)
    sims = embs @ embs.T

    # Union-find on cluster reps
    cids = [c for c, _ in rep_paths]
    parent = {c: c for c in cids}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    n = len(cids)
    for i in range(n):
        for j in range(i + 1, n):
            if sims[i, j] >= sim_thresh:
                union(cids[i], cids[j])

    merged: dict[int, list[int]] = {}
    for cid, idxs in clusters.items():
        root = find(cid)
        merged.setdefault(root, []).extend(idxs)
    return merged


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images_root")
    ap.add_argument("--out-dir", default="data/dedup")
    ap.add_argument("--phash-hamming", type=int, default=4)
    ap.add_argument("--clip", action="store_true")
    ap.add_argument("--clip-sim", type=float, default=0.92)
    args = ap.parse_args()

    root = Path(args.images_root)
    out = Path(args.out_dir)
    (out / "kept").mkdir(parents=True, exist_ok=True)

    all_images = sorted(p for p in root.rglob("*") if p.suffix.lower() in IMG_EXTS)
    print(f"Found {len(all_images)} images under {root}")

    items = compute_phashes(all_images)
    print(f"pHash complete: {len(items)} images")

    clusters = cluster_phash(items, args.phash_hamming)
    print(f"pHash clusters: {len(clusters)}")

    if args.clip:
        clusters = refine_with_clip(items, clusters, args.clip_sim)
        print(f"CLIP-refined clusters: {len(clusters)}")

    # Emit kept manifest — one representative per cluster (highest res).
    kept_manifest = out / "kept_manifest.jsonl"
    kept_n = 0
    with kept_manifest.open("w", encoding="utf-8") as f:
        for cid, idxs in clusters.items():
            best = max(idxs, key=lambda k: items[k][2][0] * items[k][2][1])
            p, ph, size = items[best]
            # Tag every member with this cluster_id for split integrity.
            for k in idxs:
                rec = {
                    "path": str(items[k][0]),
                    "cluster_id": cid,
                    "is_kept": (k == best),
                    "phash": str(items[k][1]),
                    "width": items[k][2][0],
                    "height": items[k][2][1],
                }
                f.write(json.dumps(rec) + "\n")
            kept_n += 1

    # Report
    n = len(items)
    report = {
        "input_count": n,
        "kept_count": kept_n,
        "duplicate_count": n - kept_n,
        "duplicate_rate": round((n - kept_n) / n, 4) if n else 0,
        "phash_hamming": args.phash_hamming,
        "clip_used": args.clip,
        "clip_sim": args.clip_sim if args.clip else None,
    }
    (out / "dedup_report.json").write_text(json.dumps(report, indent=2))

    # pHash index (for incremental dedup later)
    with (out / "phash_index.pkl").open("wb") as f:
        pickle.dump({"items": [(str(p), str(ph), sz) for p, ph, sz in items]}, f)

    print(f"\nKept {kept_n}/{n}  ({report['duplicate_rate']*100:.1f}% duplicates)")
    print(f"Report: {out / 'dedup_report.json'}")
    print(f"Manifest: {kept_manifest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
