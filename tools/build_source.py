#!/usr/bin/env python3
"""Build the patched `cosmos_policy` tree that every GPU step puts on PYTHONPATH (SOURCE_DIR, default build/source).

  python tools/build_source.py --upstream DIR    # DIR = a git clone of https://github.com/ManishGovind/REGEN
  python tools/build_source.py --verify-only     # check an existing build against configs/source-manifest.json

Only the pinned commit is read (`git archive`); the clone is never modified. The build is upstream `cosmos_policy/` +
`pyproject.toml` at that commit with patches/0*.patch applied in order, then every file listed in the manifest is compared
with its recorded sha256.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
MANIFEST = REPO / "configs/source-manifest.json"


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def verify(root, manifest):
    return [rel for rel, expected in manifest["files"].items() if not (root / rel).is_file() or sha256(root / rel) != expected]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=Path(os.environ.get("SOURCE_DIR", REPO / "build/source")))
    ap.add_argument("--upstream", type=Path, default=os.environ.get("UPSTREAM_DIR"))
    ap.add_argument("--verify-only", action="store_true")
    ap.add_argument("--force", action="store_true", help="replace an existing build directory")
    args = ap.parse_args()
    manifest = json.loads(MANIFEST.read_text())
    commit = manifest["commit"]
    if not args.verify_only:
        if args.upstream is None:
            ap.error(f"--upstream (or UPSTREAM_DIR): a git clone of {manifest['upstream']}")
        if args.out.exists():
            if not args.force:
                sys.exit(f"{args.out} exists; --force rebuilds it, --verify-only checks it")
            shutil.rmtree(args.out)
        args.out.mkdir(parents=True)
        head = subprocess.run(["git", "-C", str(args.upstream), "rev-parse", f"{commit}^{{commit}}"], capture_output=True, text=True)
        if head.stdout.strip() != commit:
            sys.exit(f"{args.upstream} does not contain commit {commit}")
        tar = subprocess.run(["git", "-C", str(args.upstream), "archive", commit, "cosmos_policy", "pyproject.toml"],
                             check=True, capture_output=True)
        subprocess.run(["tar", "-x", "-C", str(args.out)], input=tar.stdout, check=True)
        # a throwaway repository at the build root makes `git apply` resolve paths relative to it (inside another
        # repository it would silently skip paths outside that repository's index)
        subprocess.run(["git", "init", "-q", "."], cwd=args.out, check=True)
        patches = sorted((REPO / "patches").glob("0*.patch"))
        for patch in patches:
            result = subprocess.run(["git", "apply", "--whitespace=nowarn", str(patch)], cwd=args.out, capture_output=True, text=True)
            if result.returncode:
                sys.exit(f"patch failed: {patch.name}\n{result.stderr}")
        shutil.rmtree(args.out / ".git")
        print(f"built {args.out} from {commit[:7]} + {len(patches)} patches")
    bad = verify(args.out, manifest)
    if bad:
        sys.exit(f"FAIL: {len(bad)} of {len(manifest['files'])} files differ from the manifest, e.g. {bad[:10]}")
    print(f"OK: all {len(manifest['files'])} files match configs/source-manifest.json")


if __name__ == "__main__":
    main()
