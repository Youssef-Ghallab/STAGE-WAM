"""VFD cell weights -> focus.json: a probability for every replay item, read by the continual trainer (--replay-focus).

Item probability = its usual share (old task uniform, then item uniform within the task) x its cell's weight, normalized; uniform
within a cell. With --focus-share s the trainer draws a share s of the replay items from this distribution and the rest as usual.

  python -m star.vfd.focus --cell-weights VFD/cell_weights.json --replay-dir REPLAY --stats normalization.json \
      --rollout-manifest ROLLOUTS/manifest.jsonl --out VFD --focus-share 0.75
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def focus_from_weights(cells, weights, base):
    missing = sorted({f"{t}:{p}" for t, p in cells} - set(weights))
    if missing:
        raise ValueError(f"no VFD weight for replay cells {missing}")
    w = np.array([float(weights[f"{t}:{p}"]) for t, p in cells], dtype=np.float64)
    if not np.isfinite(w).all() or (w <= 0).any():
        raise ValueError("cell weights must be finite and positive")
    probs = base * w
    return probs / probs.sum()

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cell-weights", type=Path, required=True)
    ap.add_argument("--replay-dir", type=Path, required=True)
    ap.add_argument("--stats", type=Path, required=True)
    ap.add_argument("--rollout-manifest", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--focus-share", type=float, default=0.75, help="the trainer's --focus-share, for the expected per-cell shares only")
    args = ap.parse_args(argv)
    from star.train.continual_data import ReplayDataset, load_statistics, sha256_file
    from star.train.transitions import T5_PATH
    from star.vfd.cells import item_cells, usual_share

    manifest = json.loads((args.replay_dir / "manifest.json").read_text())
    task_ids = sorted(int(entry["task_id"]) for entry in manifest["files"])
    replay = ReplayDataset(args.replay_dir, task_ids, load_statistics(args.stats), T5_PATH, use_image_aug=False)
    cells = item_cells(replay, args.rollout_manifest)
    items = [replay.describe(i) for i in range(len(replay))]
    task = np.array([c[0] for c in cells])
    base = usual_share(task)
    weights = json.loads(args.cell_weights.read_text())
    probs = focus_from_weights(cells, weights, base)
    trained = (1 - args.focus_share) * base + args.focus_share * probs
    per_cell = {}
    for c in sorted(set(cells)):
        m = np.array([x == c for x in cells])
        per_cell[f"{c[0]}/{c[1]}"] = {"items": int(m.sum()), "weight": float(weights[f"{c[0]}:{c[1]}"]), "usual_share": float(base[m].sum()),
                                      "focus_share": float(probs[m].sum()), "trained_share": float(trained[m].sum()),
                                      "ratio": float(trained[m].sum() / base[m].sum())}
    per_task = {str(t): {"usual": float(base[task == t].sum()), "trained": float(trained[task == t].sum())} for t in task_ids}
    payload = {"replay_dir": str(args.replay_dir.resolve()), "replay_manifest_sha256": sha256_file(args.replay_dir / "manifest.json"),
               "cell_weights": str(args.cell_weights.resolve()), "cell_weights_sha256": hashlib.sha256(args.cell_weights.read_bytes()).hexdigest(),
               "score": "per (task, anchor phase) cell: VFD(student, teacher) / VFD(teacher noise floor), last 3 of 5 action-denoising steps, dev anchors",
               "rule": "p_i proportional to usual share x cell weight; uniform within a cell", "focus_share_assumed": args.focus_share,
               "items": items, "cells": [list(c) for c in cells], "focus_probability": probs.tolist()}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "focus.json").write_text(json.dumps(payload))
    ratios = [v["ratio"] for v in per_cell.values()]
    summary = {"items": len(items), "focus_share_assumed": args.focus_share, "per_task": per_task, "per_cell": per_cell,
               "cell_ratio_range": {"min": min(ratios), "max": max(ratios)}}
    (args.out / "focus_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({"items": len(items), "cell_ratio_range": summary["cell_ratio_range"], "per_task": per_task}, indent=1))

if __name__ == "__main__":
    main()
