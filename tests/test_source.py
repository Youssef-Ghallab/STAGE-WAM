"""The patched cosmos_policy build is pinned: 10 patches, 546 hashed files; an existing build must match them."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


def test_manifest_and_patches():
    manifest = json.loads((REPO / "configs/source-manifest.json").read_text())
    assert manifest["commit"] == "ccee162ab2061971469e64b61daa18c460c03a80" and len(manifest["files"]) == 546
    assert len(sorted((REPO / "patches").glob("0*.patch"))) == 10


def test_existing_build_verifies():
    build = Path(os.environ.get("SOURCE_DIR", REPO / "build/source"))
    if not build.is_dir():
        pytest.skip("no build (tools/build_source.py)")
    result = subprocess.run([sys.executable, str(REPO / "tools/build_source.py"), "--verify-only", "--out", str(build)],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr
