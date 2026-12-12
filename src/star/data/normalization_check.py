"""Normalization-range gate for a stage's new task.

The min/max statistics are frozen at the base. A new task whose proprio leaves [-1, 1] under them on more than --threshold of its
frames (any dimension) needs a declared policy: keep (values enter unclipped) or clip (COSMOS_POLICY_CLIP_NORMALIZED_PROPRIO=1). LIBERO-Long
tasks 6-9 pass without a policy.

  python -m star.data.normalization_check --stats normalization.json (--demo FILE ... | --demo-dir DIR --task-ids 7) [--policy keep|clip] [--out report.json]
Exit 0: pass; 2: out of range and no policy; 3: unsupported policy; 1: bad input.
"""

import argparse
import json
import sys
from pathlib import Path

import h5py
import numpy as np

POLICIES = ("keep", "clip")

DIMS = ["left_finger", "right_finger", "eef_x", "eef_y", "eef_z", "quat_x", "quat_y", "quat_z", "quat_w"]

def load_stats(path):
    stats = json.loads(Path(path).read_text())
    low, high = np.asarray(stats["proprio_min"], dtype=np.float64), np.asarray(stats["proprio_max"], dtype=np.float64)
    if low.shape != (9,) or high.shape != (9,) or np.any(high <= low):
        raise ValueError(f"{path}: invalid proprio_min/proprio_max")
    return low, high

def demo_file(demo_dir, task_id):
    from star import tasks
    return Path(demo_dir) / tasks.hdf5_name(int(task_id))

def report_file(path, low, high):
    """Fractions of frames whose normalized proprio leaves [-1, 1], per dimension and for any dimension."""
    with h5py.File(path, "r") as f:
        rows = np.concatenate([f["data"][d]["robot_states"][:].astype(np.float64) for d in f["data"]])
    n = 2 * ((rows - low) / (high - low)) - 1
    outside = np.abs(n) > 1.0
    return {"file": str(path), "frames": int(len(rows)),
            "per_dim_fraction_outside": {d: float(outside[:, i].mean()) for i, d in enumerate(DIMS)},
            "any_dim_fraction_outside": float(outside.any(axis=1).mean()),
            "normalized_min": n.min(axis=0).round(4).tolist(), "normalized_max": n.max(axis=0).round(4).tolist()}

def evaluate(files, low, high, threshold, policy):
    rows = [report_file(f, low, high) for f in files]
    worst = max((r["any_dim_fraction_outside"] for r in rows), default=0.0)
    over = [r["file"] for r in rows if r["any_dim_fraction_outside"] > threshold]
    if policy is None:
        status, code = ("pass", 0) if not over else ("out_of_range_no_policy", 2)
    elif policy in POLICIES:
        status, code = f"policy_{policy}", 0
    else:
        status, code = f"unsupported_policy_{policy}", 3
    return {"threshold": threshold, "policy": policy, "status": status, "worst_any_dim_fraction": worst,
            "files_over_threshold": over, "files": rows, "env": {"COSMOS_POLICY_CLIP_NORMALIZED_PROPRIO": "1" if policy == "clip" else None}}, code

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stats", type=Path, required=True)
    ap.add_argument("--demo", type=Path, nargs="*", default=[])
    ap.add_argument("--demo-dir", type=Path)
    ap.add_argument("--task-ids", type=int, nargs="*", default=[])
    ap.add_argument("--threshold", type=float, default=0.05)
    ap.add_argument("--policy", default=None)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)
    files = list(a.demo) + [demo_file(a.demo_dir, t) for t in a.task_ids]
    if a.task_ids and a.demo_dir is None:
        ap.error("--task-ids needs --demo-dir")
    if not files:
        ap.error("no demo files: give --demo or --demo-dir with --task-ids")
    missing = [str(f) for f in files if not Path(f).is_file()]
    if missing:
        print(f"missing demo files: {missing}", file=sys.stderr)
        return 1
    low, high = load_stats(a.stats)
    report, code = evaluate(files, low, high, a.threshold, a.policy)
    report["stats"] = str(a.stats)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(report, indent=1) + "\n")
    if not a.quiet:
        for r in report["files"]:
            print(f"{Path(r['file']).name}: {r['frames']} frames, any-dim outside [-1,1] {r['any_dim_fraction_outside']:.3f}, "
                  f"eef_x {r['per_dim_fraction_outside']['eef_x']:.3f} (min {r['normalized_min'][2]:.2f})")
        print(f"normalization gate: {report['status']} (threshold {a.threshold}, policy {a.policy})")
        if code == 2:
            print("declare normalization.policy keep or clip in the recipe (see normalization_check.py --help)", file=sys.stderr)
        if code == 3:
            print(f"policy {a.policy!r} is not supported; use keep or clip", file=sys.stderr)
    return code

if __name__ == "__main__":
    sys.exit(main())
