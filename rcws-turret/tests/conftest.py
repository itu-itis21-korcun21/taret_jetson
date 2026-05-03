"""Shared pytest fixtures for rcws-turret pipeline tests.

Tests run against the real scripts in `scripts/` via subprocess. We synthesize
inputs (manifests, images, source_manifest.json) so no external data is required.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS = REPO_ROOT / "scripts"


@pytest.fixture(scope="session")
def repo_root() -> Path:
    return REPO_ROOT


@pytest.fixture(scope="session")
def python_bin() -> str:
    """Prefer the venv python so test runs match production runs."""
    venv = REPO_ROOT / ".venv" / "bin" / "python"
    return str(venv) if venv.exists() else sys.executable


def run_script(python_bin: str, script_name: str, *args: str,
               cwd: Path | None = None) -> subprocess.CompletedProcess:
    """Invoke a pipeline script and return the completed process."""
    script = SCRIPTS / script_name
    cmd = [python_bin, str(script), *args]
    env = os.environ.copy()
    env.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    return subprocess.run(
        cmd,
        cwd=str(cwd or REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
    )


@pytest.fixture
def runner(python_bin):
    def _run(script_name: str, *args: str, cwd: Path | None = None):
        return run_script(python_bin, script_name, *args, cwd=cwd)
    return _run


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")
