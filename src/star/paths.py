"""Filesystem roots. Nothing else in `star` hard-codes an absolute path.

  STAR_DATASETS   directory holding LIBERO-Cosmos-Policy/ (default: $ARTIFACTS/datasets)
  ARTIFACTS       weights and datasets (default: <repo>/artifacts)
"""

import os
from pathlib import Path

REPO_ROOT = Path(os.environ.get("REPO_ROOT", Path(__file__).resolve().parents[2]))
ARTIFACTS = Path(os.environ.get("ARTIFACTS", REPO_ROOT / "artifacts"))
DATASETS = Path(os.environ.get("STAR_DATASETS", ARTIFACTS / "datasets"))
T5_PKL = DATASETS / "LIBERO-Cosmos-Policy/success_only/t5_embeddings.pkl"
