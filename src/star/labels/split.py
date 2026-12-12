"""Whole-episode train / dev split of the suite (LIBERO-Long by default), written before any frame is extracted (CPU).

One dev episode per task = the lowest-numbered demo with number % 10 == 5 present; every other demo trains; no test split.

  python -m star.labels.split --source libero_10_regen --output LABELS/split
"""

import argparse
import json
from pathlib import Path

import h5py

from star.data.common import choose_split, demo_number, sha256_file
from star.tasks import BASE_TASKS, EPISODE_PREFIX, STAGE_TASKS, TASKS, hdf5_name

SPLIT_RULE = ("one dev episode per task = the lowest-numbered demo with number % 10 == 5 present in the HDF5; "
              "every other demo is train; no test split")

def build(source):
    source = Path(source).resolve()
    episodes, files = [], {}
    for task_id in sorted(TASKS):
        path = source / hdf5_name(task_id)
        with h5py.File(path, "r") as handle:
            split = choose_split(list(handle["data"].keys()))
            for name in sorted(split, key=demo_number):
                episodes.append({"task_id": task_id, "source_demo": name, "episode": f"{EPISODE_PREFIX}_{task_id}/{name}", "split": split[name],
                                 "num_frames": len(handle["data"][name]["actions"]), "source_hdf5": str(path)})
        files[task_id] = {"file": path.name, "size": path.stat().st_size, "sha256": sha256_file(path), "demos": len(split),
                          "dev_demo": next(n for n, s in split.items() if s == "dev"), "train_demos": sum(s == "train" for s in split.values()),
                          "train_frames": sum(e["num_frames"] for e in episodes if e["task_id"] == task_id and e["split"] == "train")}
    check(episodes)
    manifest = {"split_rule": SPLIT_RULE, "base_tasks": list(BASE_TASKS), "stage_tasks": list(STAGE_TASKS), "tasks": {str(k): TASKS[k] for k in TASKS},
                "files": {str(k): v for k, v in files.items()}, "episodes": len(episodes)}
    return episodes, manifest

def check(episodes):
    train = {(e["task_id"], e["source_demo"]) for e in episodes if e["split"] == "train"}
    dev = {(e["task_id"], e["source_demo"]) for e in episodes if e["split"] == "dev"}
    if train & dev:
        raise AssertionError("Split overlap")
    if sorted(t for t, _ in dev) != sorted(TASKS):
        raise AssertionError("Not exactly one dev episode per task")
    if len(train) + len(dev) != len(episodes):
        raise AssertionError("Duplicate episode rows")

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Use a new output directory: {args.output}")
    episodes, manifest = build(args.source)
    args.output.mkdir(parents=True)
    (args.output / "episodes.jsonl").write_text("".join(json.dumps(e, sort_keys=True) + "\n" for e in episodes))
    (args.output / "split_manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    for k, v in manifest["files"].items():
        print(f"task {k}: dev {v['dev_demo']}, {v['train_demos']} train demos, {v['train_frames']} train frames")
    print(f"{len(episodes)} episodes; wrote {args.output}")

if __name__ == "__main__":
    main()
