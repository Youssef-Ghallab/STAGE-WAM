"""star.eval.metrics and star.eval.results."""
import json

from star.eval import metrics, results

PUBLISHED = {0: [49, 47, 38, 47, 43, 50], 1: [46, 46, 33, 47, 41, 48, 43], 2: [49, 38, 36, 49, 34, 47, 41, 46],
             3: [43, 40, 37, 41, 37, 48, 44, 50, 32], 4: [38, 32, 2, 34, 38, 50, 39, 50, 34, 41]}


def test_published_3_chunk_run():
    stages = {s: {str(k): {"episodes": 50, "successes": v} for k, v in enumerate(row)} for s, row in PUBLISHED.items()}
    m = metrics.metrics(stages)
    assert (m["FWT"], m["NBT"], m["AUC"]) == (87.2, 6.9, 82.0)
    assert m["old_task_success"] == {"1": 87.0, "2": 84.0, "3": 85.0, "4": 70.4}


def test_results_from_logs(tmp_path):
    (tmp_path / "eval_task0.log").write_text("...\nTotal episodes: 50\nTotal successes: 41\n")
    (tmp_path / "eval_task1.log").write_text("crashed\n")
    assert results.main(["--logs", str(tmp_path), "--tasks", "0-1", "--out", str(tmp_path / "r.json")]) == 1
    record = json.loads((tmp_path / "r.json").read_text())
    assert record["tasks"] == {"0": {"episodes": 50, "successes": 41}, "1": None} and not record["complete"]
