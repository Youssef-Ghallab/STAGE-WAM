"""Training data of stage 0 (tasks 0-5), CPU only.

  split          from the dense labels: one dev episode per task = the lowest-numbered demo with number % 10 == 5; every other demo
                 trains; no test split
  normalization  the native LIBERODataset statistics function on the TRAINING episodes of tasks 0-5 (actions and robot_states as
                 float32), written as native/dataset_statistics.json beside symlinks to the six HDF5 files (so the native loader reads
                 it instead of recomputing) and copied byte for byte to normalization.json; --base-statistics only adds a comparison
  anchor rows    every frame of every training episode; phase = the dense monotone judge label; prompt = tasks.phase_prompt;
                 proprio = proprio.synchronized_proprio normalized with these statistics (no clipping)
  evaluation     dev.jsonl: the middle frame of each judge-phase run of the dev episode; dev_geometry.jsonl: the same frames with
                 equal-time phase prompts; train_eval.jsonl: one fixed training frame per task x phase; JPEG bytes in eval_images/

  python -m star.data.base --source libero_10_regen --dense-labels dense_labeled.jsonl --output RUNS/base/data
"""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import h5py
import numpy as np

from star import tasks
from star.data import proprio as data_0_4
from star.data.common import (
    STAT_KEYS,
    fit_statistics,
    frame_bytes,
    post_normalization_statistics,
    sha256_file,
)
from star.utils import source_tree_sha256, write_json, write_jsonl

TASK_IDS = tasks.BASE_TASKS

SPLIT_RULE = ("one dev episode per task = the lowest-numbered demo with number % 10 == 5 present in the HDF5; every other demo of tasks 0-5 is train; "
              "no test split (prepare_long_split.py)")

def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]

def demo_number(name):
    return int(name.removeprefix("demo_"))

def prepare(source, dense_labels, base_statistics, output, limit_demos=0):
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"Use a new output directory: {output}")
    source = Path(source).resolve()
    dense = [r for r in read_jsonl(dense_labels) if r["task_id"] in TASK_IDS]
    if limit_demos:   # debug: first N demos of every task
        train_demos, dev_demos = defaultdict(set), set()
        for r in dense:
            (dev_demos if r["split"] == "dev" else train_demos[r["task_id"]]).add((r["task_id"], r["source_demo"]) if r["split"] == "dev" else r["source_demo"])
        keep = set(dev_demos) | {(t, d) for t, ds in train_demos.items() for d in sorted(ds, key=demo_number)[:limit_demos]}
        dense = [r for r in dense if (r["task_id"], r["source_demo"]) in keep]
    output.mkdir(parents=True)
    (output / "native").mkdir()
    (output / "eval_images").mkdir()

    # ---- episodes and split (from the dense labels, which carry the split of prepare_long_split.py)
    episodes, files = [], {}
    by_episode = defaultdict(list)
    for r in dense:
        by_episode[(r["task_id"], r["source_demo"])].append(r)
    for (task, demo), rows in sorted(by_episode.items(), key=lambda kv: (kv[0][0], demo_number(kv[0][1]))):
        rows.sort(key=lambda r: r["source_frame"])
        if [r["source_frame"] for r in rows] != list(range(len(rows))) or len({r["split"] for r in rows}) != 1:
            raise AssertionError(f"Dense labels of task {task} {demo} are not one contiguous episode of one split")
        episodes.append({"task_id": task, "source_demo": demo, "episode": rows[0]["episode"], "split": rows[0]["split"], "num_frames": len(rows),
                         "source_hdf5": rows[0]["source_hdf5"]})
    for task in TASK_IDS:
        path = source / tasks.hdf5_name(task)
        if not limit_demos and not path.is_file():
            raise FileNotFoundError(path)
        stat = path.stat()
        files[task] = {"path": str(path), "size": stat.st_size, "sha256": sha256_file(path)}
        mine = [e for e in episodes if e["task_id"] == task]
        files[task].update(demos=len(mine), dev_demo=next(e["source_demo"] for e in mine if e["split"] == "dev"),
                           train_demos=sum(e["split"] == "train" for e in mine))
        (output / "native" / path.name).symlink_to(path)
        print(f"task {task}: dev {files[task]['dev_demo']}, {files[task]['train_demos']} train demos", flush=True)
    train_set = {(e["task_id"], e["source_demo"]) for e in episodes if e["split"] == "train"}
    dev_set = {(e["task_id"], e["source_demo"]) for e in episodes if e["split"] == "dev"}
    if train_set & dev_set or sorted(t for t, _ in dev_set) != sorted(TASK_IDS):
        raise AssertionError("Split overlap or not exactly one dev episode per task")
    write_jsonl(output / "episodes.jsonl", episodes)

    # ---- normalization from the training episodes only
    native_train = []
    for e in episodes:
        if e["split"] == "train":
            with h5py.File(e["source_hdf5"], "r") as handle:
                demo = handle["data"][e["source_demo"]]
                native_train.append({"actions": demo["actions"][:], "proprio": demo["robot_states"][:]})
    statistics = fit_statistics(native_train)
    write_json(output / "native" / "dataset_statistics.json", statistics)
    write_json(output / "native" / "dataset_statistics_post_norm.json", post_normalization_statistics(native_train, statistics))
    (output / "normalization.json").write_bytes((output / "native" / "dataset_statistics.json").read_bytes())
    del native_train

    # ---- rows
    audit = {"frame0_corrected": 0, "max_later_discrepancy": 0.0, "normalized_outside_unit_interval": 0, "values": 0}
    handles = {}

    def build_row(r, count_audit):
        h = handles.setdefault(r["source_hdf5"], h5py.File(r["source_hdf5"], "r"))
        demo = h["data"][r["source_demo"]]
        state, discrepancy = data_0_4.synchronized_proprio(demo, r["source_frame"])
        if count_audit:
            if r["source_frame"] == 0:
                audit["frame0_corrected"] += int(discrepancy > 1e-4)
            else:
                audit["max_later_discrepancy"] = max(audit["max_later_discrepancy"], discrepancy)
        normalized = data_0_4.normalize_proprio(state, statistics)
        if count_audit:
            audit["normalized_outside_unit_interval"] += int(np.sum(np.abs(normalized) > 1))
            audit["values"] += normalized.size
        task = r["task_id"]
        return {"task_id": task, "task_description": tasks.TASKS[task], "source_hdf5": r["source_hdf5"], "source_demo": r["source_demo"], "episode": r["episode"],
                "split": r["split"], "source_frame": r["source_frame"], "sample_id": r["sample_id"], "phase_id": r["phase_id"],
                "phase_description": tasks.phase_descriptions(task)[r["phase_id"] - 1], "prompt": tasks.phase_prompt(task, r["phase_id"]),
                "time_phase_id": r["time_phase_id"], "progress": r["progress"], "progress_source": "time",
                "proprio": state.tolist(), "proprio_normalized": normalized.tolist(), "quaternion_order": "xyzw",
                "proprio_source": "measured_obs_t0" if r["source_frame"] == 0 else "robot_states_audited", "image_orientation": "source_hdf5_no_flip",
                "primary_image_sha256": r["primary_image_sha256"], "wrist_image_sha256": r["wrist_image_sha256"],
                "judge_label_frame": r["judge_label_frame"], "judge_label_distance": r["judge_label_distance"], "judge_label_reason": r["judge_label_reason"]}

    rows = []
    for r in sorted(dense, key=lambda r: (r["task_id"], demo_number(r["source_demo"]), r["source_frame"])):
        if r["split"] == "train":
            rows.append(build_row(r, True))
    print(f"{len(rows)} dense anchor rows", flush=True)

    def pick_middle(episode_rows):
        by_phase = defaultdict(list)
        for r in sorted(episode_rows, key=lambda r: r["source_frame"]):
            by_phase[r["phase_id"]].append(r)
        return {phase: items[len(items) // 2] for phase, items in sorted(by_phase.items())}

    def export(row, kind):
        h = handles.setdefault(row["source_hdf5"], h5py.File(row["source_hdf5"], "r"))
        demo = h["data"][row["source_demo"]]
        agent, wrist = frame_bytes(demo["obs/agentview_rgb_jpeg"], row["source_frame"]), frame_bytes(demo["obs/eye_in_hand_rgb_jpeg"], row["source_frame"])
        if (hashlib.sha256(agent).hexdigest(), hashlib.sha256(wrist).hexdigest()) != (row["primary_image_sha256"], row["wrist_image_sha256"]):
            raise AssertionError(f"Image bytes changed: {row['sample_id']}")
        stem = output / "eval_images" / kind / f"task_{row['task_id']}_{row['source_demo']}_frame_{row['source_frame']:04d}"
        stem.parent.mkdir(parents=True, exist_ok=True)
        out = dict(row, geometry_phase_id=row["time_phase_id"])
        for field, content, suffix in (("primary_image", agent, "agent"), ("wrist_image", wrist, "wrist")):
            path = Path(f"{stem}_{suffix}.jpg")
            path.write_bytes(content)
            out[field] = str(path)
        return out

    dense_by_episode = {k: v for k, v in by_episode.items()}
    labelled = {k: [build_row(r, False) for r in v] for k, v in dense_by_episode.items() if k in dev_set}
    dev_rows, missing_dev = [], []
    for task in TASK_IDS:
        name = files[task]["dev_demo"]
        picks = pick_middle(labelled[(task, name)])
        for phase in range(1, tasks.num_phases(task) + 1):
            if phase in picks:
                dev_rows.append(export(picks[phase], "dev"))
            else:
                missing_dev.append({"task_id": task, "phase_id": phase, "dev_demo": name})
    dev_geometry = [dict(r, phase_id=r["time_phase_id"], judge_phase_id=r["phase_id"], phase_description=tasks.phase_descriptions(r["task_id"])[r["time_phase_id"] - 1],
                         prompt=tasks.phase_prompt(r["task_id"], r["time_phase_id"])) for r in dev_rows]
    train_eval = []
    train_by_episode = {k: v for k, v in dense_by_episode.items() if k in train_set}
    for task in TASK_IDS:
        for phase in range(1, tasks.num_phases(task) + 1):
            for name in sorted((d for (t, d) in train_by_episode if t == task), key=demo_number):
                phase_rows = [r for r in train_by_episode[(task, name)] if r["phase_id"] == phase]
                if phase_rows:
                    train_eval.append(export(build_row(phase_rows[len(phase_rows) // 2], False), "train"))
                    break
    for h in handles.values():
        h.close()
    write_jsonl(output / "train.jsonl", rows)
    write_jsonl(output / "dev.jsonl", dev_rows)
    write_jsonl(output / "dev_geometry.jsonl", dev_geometry)
    write_jsonl(output / "train_eval.jsonl", train_eval)

    # ---- checks
    cells = Counter((r["task_id"], r["phase_id"]) for r in rows)
    expected_cells = {(t, p) for t in TASK_IDS for p in range(1, tasks.num_phases(t) + 1)}
    if set(cells) != expected_cells:
        raise ValueError(f"Dense training rows cover {len(cells)} of {len(expected_cells)} cells")
    if {(r["task_id"], r["source_demo"]) for r in rows} != train_set:
        raise AssertionError("Dense rows do not cover exactly the training episodes")
    if {(r["task_id"], r["source_demo"]) for r in dev_rows} & train_set:
        raise AssertionError("A dev evaluation row comes from a training episode")

    # ---- prompts and embeddings plan
    prompts = [{"task_id": t, "phase_id": p, "task_description": tasks.TASKS[t], "phase_description": tasks.phase_descriptions(t)[p - 1],
                "prompt": tasks.phase_prompt(t, p), "prompt_function": tasks.PROMPT_FUNCTION} for t in TASK_IDS for p in range(1, tasks.num_phases(t) + 1)]
    write_json(output / "prompts.json", prompts)
    write_json(output / "embeddings_plan.json", {
        "encoder": "google-t5/t5-11b (HF cache refs/main, offline), fp32 forward, cast to bf16, [1, 512, 1024] per prompt",
        "procedure": "cosmos_policy._src.predict2.inference.get_t5_emb.get_text_embedding, as train.prepare_text",
        "compute": sorted(p["prompt"] for p in prompts),
        "verification": "one plain task prompt is recomputed and compared with the evaluator's t5_embeddings.pkl (exact or within bf16 tolerance, recorded)",
        "output": "<experiment>/text_embeddings/text_embeddings.pt (+ text_embeddings_record.json)"})

    # ---- normalization report
    base = json.loads(Path(base_statistics).read_text()) if base_statistics else None
    comparison = {key: {"new": statistics[key], "base": base[key], "new_minus_base": (np.asarray(statistics[key]) - np.asarray(base[key])).tolist()}
                  for key in STAT_KEYS + ("actions_mean", "proprio_mean")} if base else None
    write_json(output / "normalization_report.json", {
        "fitted_on": "training episodes of tasks 0-5 (dev episodes excluded), native arrays: actions and robot_states (float32, every frame), native calculate_dataset_statistics",
        "train_episodes": len(train_set), "train_frames": sum(e["num_frames"] for e in episodes if e["split"] == "train"),
        "base_statistics": str(base_statistics) if base_statistics else None,
        "base_statistics_sha256": sha256_file(Path(base_statistics)) if base_statistics else None,
        "base_lineage": ("none: REGEN released no LIBERO-Long statistics" if tasks.SUITE == "libero_10" else "none: fitted here") if not base_statistics else "reference file given on the command line",
        "statistics": statistics,
        "new_sha256": sha256_file(output / "normalization.json"), "comparison": comparison,
        "anchor_proprio_outside_unit_interval": {"count": audit["normalized_outside_unit_interval"], "values": audit["values"]}})

    manifest = {
        "task_suite": tasks.SUITE, "task_ids": list(TASK_IDS), "tasks": {str(k): tasks.TASKS[k] for k in TASK_IDS},
        "split_rule": SPLIT_RULE, "files": {str(k): v for k, v in files.items()},
        "episodes": {"train": len(train_set), "dev": len(dev_set)},
        "train_episodes_per_task": {str(t): sum(1 for e in train_set if e[0] == t) for t in TASK_IDS},
        "train_frames_per_task": {str(t): sum(r["task_id"] == t for r in rows) for t in TASK_IDS},
        "train_rows": len(rows), "cell_counts": {f"{t}:{p}": n for (t, p), n in sorted(cells.items())},
        "time_phase_cell_counts": {f"{t}:{p}": n for (t, p), n in sorted(Counter((r["task_id"], r["time_phase_id"]) for r in rows).items())},
        "dense_agreement_with_time_phase": sum(r["phase_id"] == r["time_phase_id"] for r in rows) / len(rows),
        "dev_rows": len(dev_rows), "dev_missing_cells": missing_dev, "train_eval_rows": len(train_eval),
        "num_phases": {str(t): tasks.num_phases(t) for t in TASK_IDS},
        "phase_label_source": "Qwen3.8-27B v3 few-shot judge, K phases per task (sparse, every 4th frame), monotone per episode (relabel_monotone_long.py: sandwich run 2 for every task), "
                              "densified to every frame by the nearest labelled frame (ties to the earlier frame); judge/REPORT.md",
        "geometry_phase_rule": f"none for {tasks.SHORT}: `time_phase_id` = min(K, 1 + floor(progress * K / 100)) with progress = 100 * frame / (length - 1); "
                               "dev_geometry.jsonl and the `geometry_phase_id` key of the evaluation rows hold this TIME-BASED phase",
        "proprio": "data.synchronized_proprio (obs-based at frame 0), normalized with normalization.json (no clipping)",
        "proprio_order": data_0_4.STATE_ORDER, "proprio_audit": audit,
        "normalization_sha256": sha256_file(output / "normalization.json"), "native_data_dir": str(output / "native"),
        "dense_labels": str(dense_labels), "dense_labels_sha256": sha256_file(Path(dense_labels)), "phase_texts_sha256": tasks.texts_sha256(),
        "base_lineage_limitation": "Initialised from the Cosmos-Predict2-2B-Video2World checkpoint (no LIBERO exposure). Dev is one episode per task "
                                   "(6 episodes) and there is no test split.",
        "source_tree_sha256": source_tree_sha256(),
    }
    write_json(output / "manifest.json", manifest)
    print(json.dumps({k: manifest[k] for k in ("episodes", "train_episodes_per_task", "train_frames_per_task", "train_rows", "dev_rows",
                                               "dev_missing_cells", "dense_agreement_with_time_phase")}, indent=1))
    return manifest

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", type=Path, required=True, help="<suite>_regen HDF5 directory")
    parser.add_argument("--dense-labels", type=Path, required=True, help="<prefix>_dense/dense_labeled.jsonl")
    parser.add_argument("--base-statistics", type=Path, help="optional reference dataset_statistics.json (comparison only)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit-demos", type=int, default=0, help="Debug: only the first N demos of every task")
    args = parser.parse_args()
    prepare(args.source, args.dense_labels, args.base_statistics, args.output, args.limit_demos)
