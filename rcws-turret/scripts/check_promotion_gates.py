#!/usr/bin/env python3
"""
check_promotion_gates.py — Automated promotion check (Gates 1-3 from §12).

Reads:
  * configs/promotion_gates.yaml
  * experiment metrics.json (full run eval output)
  * optional slice_report.json (per-slice mAP/FP-rate)

Exits 0 if all gates pass, 1 otherwise.
Writes a gate_report.json next to the input metrics.

Gate 4 (operational) is manual — this script only covers 1-3.

Usage:
    python check_promotion_gates.py \
        --metrics experiments/exp_v4_bird_boost/metrics.json \
        --slices  experiments/exp_v4_bird_boost/slice_report.json \
        --gates   configs/promotion_gates.yaml \
        --prev-metrics models/production/yolo26s_drone_v3_metrics.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml


def load(p: str) -> dict:
    return json.loads(Path(p).read_text())


def check_aggregate(m: dict, prev: dict | None, rules: dict) -> list[tuple[str, bool, str]]:
    out = []

    # mAP@0.5 — must improve or match
    prev_map = (prev or {}).get("mAP_50", rules["mAP_50"].get("current_baseline", 0.0))
    ok = m["mAP_50"] >= prev_map - 1e-4
    out.append(("aggregate.mAP_50",
                ok,
                f"{m['mAP_50']:.4f} vs prev {prev_map:.4f}"))

    # Precision
    req = 0.90
    ok = m["precision_at_conf_0.50"] >= req
    out.append(("aggregate.precision@0.50",
                ok,
                f"{m['precision_at_conf_0.50']:.4f} (need >= {req})"))

    # Recall
    req = 0.70
    ok = m["recall_at_conf_0.50"] >= req
    out.append(("aggregate.recall@0.50",
                ok,
                f"{m['recall_at_conf_0.50']:.4f} (need >= {req})"))
    return out


def check_per_class(m: dict, prev: dict | None, rules: dict) -> list[tuple[str, bool, str]]:
    out = []
    pc = m.get("per_class", {})
    pc_prev = (prev or {}).get("per_class", {})

    def prev_ap(cls):
        return pc_prev.get(cls, {}).get("ap_50", rules[cls]["ap_50"].get("current", 0.0))

    # drone — no regression > 2 AP
    ap = pc.get("drone", {}).get("ap_50", 0.0)
    prev = prev_ap("drone")
    ok = ap >= prev - 0.02
    out.append(("per_class.drone", ok, f"AP {ap:.4f} vs prev {prev:.4f} (tol 0.02)"))

    # bird — must improve each version
    ap = pc.get("bird", {}).get("ap_50", 0.0)
    prev = prev_ap("bird")
    ok = ap > prev
    out.append(("per_class.bird", ok, f"AP {ap:.4f} vs prev {prev:.4f} (must improve)"))

    # airplane — no regression > 3 AP
    ap = pc.get("airplane", {}).get("ap_50", 0.0)
    prev = prev_ap("airplane")
    ok = ap >= prev - 0.03
    out.append(("per_class.airplane", ok, f"AP {ap:.4f} vs prev {prev:.4f} (tol 0.03)"))

    # helicopter — only activates if rules say so
    heli_rule = rules["helicopter"]["ap_50"]
    n_labels = m.get("n_helicopter_labels", 0)
    activates_at = 200
    if n_labels >= activates_at:
        ap = pc.get("helicopter", {}).get("ap_50", 0.0)
        ok = ap >= 0.40
        out.append(("per_class.helicopter", ok, f"AP {ap:.4f} (need >= 0.40 once n>=200)"))
    else:
        out.append(("per_class.helicopter", True, f"n_labels={n_labels} < {activates_at}, gate dormant"))

    return out


def check_slices(slices: dict, aggregate_map: float) -> list[tuple[str, bool, str]]:
    out = []
    if not slices:
        out.append(("slices.*", False, "slice_report.json missing"))
        return out

    g2a = slices.get("slice_ground_to_air", {}).get("mAP_50")
    if g2a is None:
        out.append(("slice.ground_to_air", False, "missing"))
    else:
        ok = g2a >= aggregate_map - 0.05
        out.append(("slice.ground_to_air", ok, f"{g2a:.4f} vs aggregate {aggregate_map:.4f} (tol 0.05)"))

    bird_fp = slices.get("slice_bird", {}).get("bird_misclass_as_drone_rate")
    if bird_fp is None:
        out.append(("slice.bird_fp_rate", False, "missing"))
    else:
        ok = bird_fp < 0.10
        out.append(("slice.bird_fp_rate", ok, f"{bird_fp:.4f} (need < 0.10)"))

    hn = slices.get("slice_hard_neg", {}).get("fp_per_1000_frames_at_0.50")
    if hn is None:
        out.append(("slice.hard_neg_fp_rate", False, "missing"))
    else:
        ok = hn < 5.0
        out.append(("slice.hard_neg_fp_rate", ok, f"{hn:.2f} (need < 5 / 1000)"))

    small = slices.get("slice_small_object", {}).get("recall_lt_32px")
    if small is None:
        out.append(("slice.small_object", False, "missing"))
    else:
        ok = small > 0.50
        out.append(("slice.small_object", ok, f"{small:.4f} (need > 0.50)"))

    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metrics", required=True)
    ap.add_argument("--slices", default=None)
    ap.add_argument("--gates", default="configs/promotion_gates.yaml")
    ap.add_argument("--prev-metrics", default=None)
    ap.add_argument("--out", default=None,
                    help="gate_report.json path (defaults to <metrics_dir>/gate_report.json)")
    args = ap.parse_args()

    m = load(args.metrics)
    prev = load(args.prev_metrics) if args.prev_metrics else None
    slices = load(args.slices) if args.slices else None
    with Path(args.gates).open() as f:
        rules = yaml.safe_load(f)

    results = []
    results.extend(check_aggregate(m, prev, rules["aggregate"]))
    results.extend(check_per_class(m, prev, rules["per_class"]))
    results.extend(check_slices(slices or {}, m.get("mAP_50", 0.0)))

    all_pass = all(ok for _, ok, _ in results)

    # Pretty output
    print("\n=== Promotion gate report ===")
    for name, ok, note in results:
        mark = "PASS" if ok else "FAIL"
        print(f"  [{mark}] {name}: {note}")
    print(f"\nOverall: {'PROMOTE' if all_pass else 'BLOCK'}")

    # Write machine-readable report
    report_path = Path(args.out) if args.out else Path(args.metrics).parent / "gate_report.json"
    report_path.write_text(json.dumps({
        "metrics_file": args.metrics,
        "prev_metrics_file": args.prev_metrics,
        "slices_file": args.slices,
        "all_pass": all_pass,
        "checks": [{"name": n, "pass": ok, "note": note} for n, ok, note in results],
    }, indent=2))

    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
