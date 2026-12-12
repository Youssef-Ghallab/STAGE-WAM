"""Replay items and their task x phase cells, and the usual (unfocused) replay share of each cell."""


import json
from pathlib import Path

import numpy as np


def item_cells(replay, rollout_manifest):
    """(task, anchor phase) per replay item, via each replay demo's source_rollout_id and the rollout manifest's anchor sample id."""
    import re

    import h5py

    from star.train.continual_data import sha256_file
    if sha256_file(rollout_manifest) != replay.manifest["rollout_manifest_sha256"]:
        raise ValueError(f"{rollout_manifest} is not the rollout manifest this replay was exported from")
    phase_of = {}
    for line in Path(rollout_manifest).read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            phase_of[r["rollout_id"]] = int(re.search(r"_phase_(\d+)_", r["qwen_sample_id"]).group(1))
    source = {}
    for name in sorted({d["file"] for d in replay.demos}):
        with h5py.File(replay.export_dir / "replay" / name, "r") as handle:
            for demo in handle["data"]:
                source[(name, demo)] = handle[f"data/{demo}"].attrs["source_rollout_id"]
    cells = []
    for demo_index, _ in replay.index:
        demo = replay.demos[demo_index]
        cells.append((demo["task"], phase_of[source[(demo["file"], demo["name"])]]))
    return cells

def usual_share(task):
    """Per-item probability under the stage's usual draw: old task uniform, then item uniform within the task."""
    task = np.asarray(task)
    counts = {t: (task == t).sum() for t in set(task.tolist())}
    return np.array([1.0 / (len(counts) * counts[t]) for t in task.tolist()])
