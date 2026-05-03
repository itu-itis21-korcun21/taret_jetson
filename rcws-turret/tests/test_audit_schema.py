"""Schema enforcement tests for audit_provenance.py.

The audit script is the single point of enforcement for the per-batch manifest
contract. These tests pin down its rejection behavior on the cases that
matter for v0.1: missing required fields, unknown tier, T5_academic abused
for training, and missing manifest in a batch directory.
"""
from __future__ import annotations

import json
from pathlib import Path

import yaml
import pytest


REQUIRED_FIELDS = [
    "batch_id", "source_tier", "license_type",
    "license_verified_by", "download_date", "approved_for",
]


def _write_approved(path: Path) -> None:
    """Minimal approved_sources.yaml for the audit script."""
    payload = {
        "tiers": {
            "T1_owned": {},
            "T2_licensed": {},
            "T3_cc_licensed": {},
            "T4_social_restricted": {},
            "T5_academic": {},
        },
        "current_sources": [
            {"name": "synthetic_clean", "audit_status": "verified"},
        ],
    }
    path.write_text(yaml.safe_dump(payload))


def _write_manifest(batch_dir: Path, **overrides) -> Path:
    base = {
        "batch_id": "TEST-001",
        "source_tier": "T3_cc_licensed",
        "license_type": "CC-BY-4.0",
        "license_verified_by": "test",
        "download_date": "2026-04-28",
        "approved_for": "training",
    }
    base.update(overrides)
    batch_dir.mkdir(parents=True, exist_ok=True)
    p = batch_dir / "source_manifest.json"
    p.write_text(json.dumps(base, indent=2))
    return p


def test_clean_manifest_passes(tmp_path, runner):
    raw = tmp_path / "raw"
    _write_manifest(raw / "synthetic_clean" / "batch_001")
    approved = tmp_path / "approved.yaml"
    _write_approved(approved)

    res = runner("audit_provenance.py",
                 "--raw-dir", str(raw),
                 "--approved", str(approved))
    assert res.returncode == 0, res.stdout + res.stderr


def test_missing_required_field_fails(tmp_path, runner):
    raw = tmp_path / "raw"
    # Drop license_type
    bad = raw / "synthetic_clean" / "batch_001" / "source_manifest.json"
    bad.parent.mkdir(parents=True, exist_ok=True)
    bad.write_text(json.dumps({
        "batch_id": "TEST-001",
        "source_tier": "T3_cc_licensed",
        "license_verified_by": "test",
        "download_date": "2026-04-28",
        "approved_for": "training",
    }))
    approved = tmp_path / "approved.yaml"
    _write_approved(approved)

    res = runner("audit_provenance.py",
                 "--raw-dir", str(raw),
                 "--approved", str(approved))
    assert res.returncode == 1
    assert "missing required field" in res.stdout
    assert "license_type" in res.stdout


def test_unknown_tier_fails(tmp_path, runner):
    raw = tmp_path / "raw"
    _write_manifest(raw / "synthetic_clean" / "batch_001",
                    source_tier="TODO_verify")
    approved = tmp_path / "approved.yaml"
    _write_approved(approved)

    res = runner("audit_provenance.py",
                 "--raw-dir", str(raw),
                 "--approved", str(approved))
    assert res.returncode == 1
    assert "not in approved_sources.yaml" in res.stdout


def test_t5_academic_for_training_fails(tmp_path, runner):
    raw = tmp_path / "raw"
    _write_manifest(raw / "synthetic_clean" / "batch_001",
                    source_tier="T5_academic", approved_for="training")
    approved = tmp_path / "approved.yaml"
    _write_approved(approved)

    res = runner("audit_provenance.py",
                 "--raw-dir", str(raw),
                 "--approved", str(approved))
    assert res.returncode == 1
    assert "T5_academic cannot be used for training" in res.stdout


def test_missing_manifest_fails(tmp_path, runner):
    raw = tmp_path / "raw"
    (raw / "synthetic_clean" / "batch_no_manifest").mkdir(parents=True)
    approved = tmp_path / "approved.yaml"
    _write_approved(approved)

    res = runner("audit_provenance.py",
                 "--raw-dir", str(raw),
                 "--approved", str(approved))
    assert res.returncode == 1
    assert "Batches missing manifest" in res.stdout


def test_strict_flags_pending_sources(tmp_path, runner):
    raw = tmp_path / "raw"
    _write_manifest(raw / "synthetic_clean" / "batch_001")
    approved = tmp_path / "approved.yaml"
    payload = yaml.safe_load(approved.read_text()) if approved.exists() else None
    payload = {
        "tiers": {"T1_owned": {}, "T2_licensed": {}, "T3_cc_licensed": {},
                  "T4_social_restricted": {}, "T5_academic": {}},
        "current_sources": [
            {"name": "legacy_pending", "audit_status": "pending"},
        ],
    }
    approved.write_text(yaml.safe_dump(payload))

    res = runner("audit_provenance.py",
                 "--raw-dir", str(raw),
                 "--approved", str(approved),
                 "--strict")
    assert res.returncode == 1
    assert "audit_status=pending" in res.stdout
