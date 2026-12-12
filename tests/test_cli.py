"""Every entry point imports and prints its help (catches broken imports after a refactor)."""
import subprocess
import sys

import pytest

ENTRY = ["labels.split", "labels.frames", "labels.judge_frames", "labels.merge", "labels.monotone", "labels.dense",
         "labels.fewshot_gallery", "labels.fewshot_page", "data.base", "data.stage", "data.prompts", "data.embeddings",
         "data.merge_eval_transitions", "data.normalization_check", "replay.anchors", "replay.rollout_input", "replay.collect",
         "replay.export", "vfd.weights", "vfd.focus", "eval.convert", "eval.results", "eval.metrics", "train.import_release"]
GPU_ENTRY = ["train.base", "train.continual", "vfd.scores", "replay.rollouts", "labels.judge", "train.verify_sharded_master"]


@pytest.mark.parametrize("module", ENTRY)
def test_help(module):
    result = subprocess.run([sys.executable, "-m", f"star.{module}", "--help"], capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stderr[-1500:]


@pytest.mark.parametrize("module", GPU_ENTRY)
def test_imports(module):
    pytest.importorskip("cosmos_policy")
    result = subprocess.run([sys.executable, "-c", f"import star.{module}"], capture_output=True, text=True, timeout=300)
    assert result.returncode == 0 or "No HIP GPUs" in result.stderr or "CUDA" in result.stderr, result.stderr[-1500:]
