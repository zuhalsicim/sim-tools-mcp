# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0

"""The vendored cooling-surrogate files and the model are byte for byte what UPSTREAM.json records."""

from __future__ import annotations

import hashlib
import json
import tomllib
from pathlib import Path

from sim_tools_mcp.schemas import LIBRARY

ROOT = Path(__file__).resolve().parents[1]
VENDORED = ROOT / "src" / "cooling_surrogate"
MODEL = ROOT / "src" / "sim_tools_mcp" / "model_v1"
MANIFEST = json.loads((VENDORED / "UPSTREAM.json").read_text())


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_vendored_files_match_the_recorded_upstream_hashes():
    present = {p.name for p in VENDORED.iterdir() if p.is_file() and p.name != "UPSTREAM.json"}
    assert present == set(MANIFEST["files_sha256"])
    for name, digest in MANIFEST["files_sha256"].items():
        assert sha(VENDORED / name) == digest, name


def test_model_files_match_and_weights_match_the_registered_hash():
    for name, digest in MANIFEST["model_files_sha256"].items():
        assert sha(MODEL / name) == digest, name
    bundle = json.loads((MODEL / "bundle.json").read_text())
    assert bundle["weights_sha256"] == sha(MODEL / "model" / "weights.pt")
    assert bundle["alias"] == "production" and bundle["gate_decision"] == "promote"


def test_the_server_and_the_readme_name_the_recorded_upstream_commit():
    assert LIBRARY["commit"] == MANIFEST["commit"]
    assert f"at commit `{MANIFEST['commit'][:12]}`" in (ROOT / "README.md").read_text(encoding="utf-8")


def test_the_wheel_carries_the_manifest_the_server_reads():
    setuptools = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["setuptools"]
    assert "UPSTREAM.json" in setuptools["package-data"]["cooling_surrogate"]
