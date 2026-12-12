"""Training data of continual stage k (task 5+k), CPU only.

The new task's demonstrations enter as anchor rows and native transitions; the old tasks enter the stage only through the frozen
teacher (replay) and, for evaluation only, through the previous data directory's dev rows.
  split          from the dense labels (same rule as the base)
  normalization  frozen: normalization.json and native/dataset_statistics*.json byte-copied from the previous data directory
  anchor rows    every frame of every training episode of the new task (format of star.data.base)
  evaluation     dev_all / dev_geometry_all / train_eval_all = the previous rows + this task's rows; prompts.json likewise
  embeddings     the previous verified T5 cache unioned with this task's extension cache (star.data.stage_common.union_embeddings)

  python -m star.data.stage --task 6 --source libero_10_regen --dense-labels dense_labeled.jsonl --base-data PREV/data \
      --base-run PREV_RUN --extension-embeddings EXT.pt --output STAGE/data --embeddings-output STAGE/text_embeddings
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
from star.data.common import frame_bytes, sha256_file
from star.data.stage_common import union_embeddings, write_data_hashes
from star.utils import source_tree_sha256, write_json, write_jsonl

SPLIT_RULE = ("from the dense labels (prepare_long_split.py): one dev episode = the lowest-numbered demo with number % 10 == 5 present in the "
              "HDF5; every other demo of the new task is train; no test split")

def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]

def demo_number(name):
    return int(name.removeprefix("demo_"))

def prepare(task_id, source, dense_labels, base_data, base_run, extension_embeddings, output, embeddings_output):
    output, base_data, base_run = Path(output).resolve(), Path(base_data).resolve(), Path(base_run).resolve()
    source = Path(source).resolve()
    if output.exists():
        raise FileExistsError(f"Use a new output directory: {output}")
    base_manifest = json.loads((base_data / "manifest.json").read_text())
    if base_manifest.get("task_suite") != tasks.SUITE:
        raise ValueError(f"{base_data}: not a {tasks.NAME} data directory")
    if "task_ids" in base_manifest:       # the Long base's data directory
        old_tasks = [int(t) for t in base_manifest["task_ids"]]
    else:                                 # an earlier stage's data directory: its old tasks plus the task it learned
        old_tasks = sorted({int(t) for t in base_manifest["old_tasks"]} | {int(base_manifest["new_task"])})
    if task_id in old_tasks or task_id not in tasks.STAGE_TASKS or task_id != max(old_tasks) + 1:
        raise ValueError(f"Task {task_id} must be the next {tasks.NAME} stage task after {old_tasks}")
    base_stats = base_data / "normalization.json"
    for name in ("normalization.json", "native/dataset_statistics.json", "native/dataset_statistics_post_norm.json"):
        if not (base_data / name).is_file():
            raise FileNotFoundError(base_data / name)
    if sha256_file(base_stats) != sha256_file(base_data / "native/dataset_statistics.json"):
        raise AssertionError("Base normalization.json differs from its native dataset_statistics.json")
    base_run_json = json.loads((base_run / "run.json").read_text())
    if base_run_json["status"] != "complete" or base_run_json["normalization_sha256"] != sha256_file(base_stats):
        raise AssertionError("Base run is not complete or used a different normalization")
    statistics = json.loads(base_stats.read_text())

    dense = [r for r in read_jsonl(dense_labels) if r["task_id"] == task_id]
    if not dense:
        raise ValueError(f"No dense labels for task {task_id} in {dense_labels}")
    path = source / tasks.hdf5_name(task_id)
    if not path.is_file():
        raise FileNotFoundError(path)
    stat = path.stat()

    output.mkdir(parents=True)
    (output / "native").mkdir()
    (output / "eval_images").mkdir()
    for name in ("normalization.json", "native/dataset_statistics.json", "native/dataset_statistics_post_norm.json"):
        (output / name).write_bytes((base_data / name).read_bytes())          # frozen, byte-identical
    (output / "native" / path.name).symlink_to(path)
    description = tasks.TASKS[task_id]

    # ---- episodes and split (carried by the dense labels)
    by_episode = defaultdict(list)
    for r in dense:
        by_episode[r["source_demo"]].append(r)
    episodes = []
    with h5py.File(path, "r") as handle:
        hdf5_demos = set(handle["data"].keys())
        for demo, rows_ in sorted(by_episode.items(), key=lambda kv: demo_number(kv[0])):
            rows_.sort(key=lambda r: r["source_frame"])
            length = len(handle["data"][demo]["actions"])
            if [r["source_frame"] for r in rows_] != list(range(length)) or len({r["split"] for r in rows_}) != 1:
                raise AssertionError(f"Dense labels of task {task_id} {demo} are not one contiguous episode of one split")
            if Path(rows_[0]["source_hdf5"]).name != path.name:
                raise AssertionError(f"Dense labels of {demo} point at {rows_[0]['source_hdf5']}")
            episodes.append({"task_id": task_id, "source_demo": demo, "episode": rows_[0]["episode"], "split": rows_[0]["split"],
                             "num_frames": length, "source_hdf5": str(path)})
    if {e["source_demo"] for e in episodes} != hdf5_demos:
        raise AssertionError(f"Dense labels cover {len(episodes)} of {len(hdf5_demos)} demos of task {task_id}")
    write_jsonl(output / "episodes.jsonl", episodes)
    dev = [e["source_demo"] for e in episodes if e["split"] == "dev"]
    if len(dev) != 1:
        raise AssertionError(f"Task {task_id} must have exactly one dev episode, found {dev}")
    dev_demo = dev[0]
    train_set = {e["source_demo"] for e in episodes if e["split"] == "train"}
    print(f"task {task_id}: dev {dev_demo}, {len(train_set)} train demos", flush=True)

    # ---- rows (prepare_long_data.build_row with the FROZEN statistics)
    audit = {"frame0_corrected": 0, "max_later_discrepancy": 0.0, "normalized_outside_unit_interval": 0, "values": 0}
    handle = h5py.File(path, "r")

    def build_row(r, count_audit):
        demo = handle["data"][r["source_demo"]]
        state, discrepancy = data_0_4.synchronized_proprio(demo, r["source_frame"])
        normalized = data_0_4.normalize_proprio(state, statistics)
        if count_audit:
            if r["source_frame"] == 0:
                audit["frame0_corrected"] += int(discrepancy > 1e-4)
            else:
                audit["max_later_discrepancy"] = max(audit["max_later_discrepancy"], discrepancy)
            audit["normalized_outside_unit_interval"] += int(np.sum(np.abs(normalized) > 1))
            audit["values"] += normalized.size
        return {"task_id": task_id, "task_description": description, "source_hdf5": str(path), "source_demo": r["source_demo"],
                "episode": r["episode"], "split": r["split"], "source_frame": r["source_frame"], "sample_id": r["sample_id"],
                "phase_id": r["phase_id"], "phase_description": tasks.phase_descriptions(task_id)[r["phase_id"] - 1],
                "prompt": tasks.phase_prompt(task_id, r["phase_id"]), "time_phase_id": r["time_phase_id"], "progress": r["progress"],
                "progress_source": "time", "proprio": state.tolist(), "proprio_normalized": normalized.tolist(), "quaternion_order": "xyzw",
                "proprio_source": "measured_obs_t0" if r["source_frame"] == 0 else "robot_states_audited",
                "image_orientation": "source_hdf5_no_flip", "primary_image_sha256": r["primary_image_sha256"],
                "wrist_image_sha256": r["wrist_image_sha256"], "judge_label_frame": r["judge_label_frame"],
                "judge_label_distance": r["judge_label_distance"], "judge_label_reason": r["judge_label_reason"]}

    rows = [build_row(r, True) for r in sorted(dense, key=lambda r: (demo_number(r["source_demo"]), r["source_frame"]))
            if r["split"] == "train"]
    print(f"{len(rows)} dense anchor rows", flush=True)

    def pick_middle(episode_rows):
        by_phase = defaultdict(list)
        for r in sorted(episode_rows, key=lambda r: r["source_frame"]):
            by_phase[r["phase_id"]].append(r)
        return {phase: items[len(items) // 2] for phase, items in sorted(by_phase.items())}

    def export(row, kind):
        demo = handle["data"][row["source_demo"]]
        agent, wrist = frame_bytes(demo["obs/agentview_rgb_jpeg"], row["source_frame"]), frame_bytes(demo["obs/eye_in_hand_rgb_jpeg"], row["source_frame"])
        if (hashlib.sha256(agent).hexdigest(), hashlib.sha256(wrist).hexdigest()) != (row["primary_image_sha256"], row["wrist_image_sha256"]):
            raise AssertionError(f"Image bytes changed: {row['sample_id']}")
        stem = output / "eval_images" / kind / f"task_{row['task_id']}_{row['source_demo']}_frame_{row['source_frame']:04d}"
        stem.parent.mkdir(parents=True, exist_ok=True)
        out = dict(row, geometry_phase_id=row["time_phase_id"])
        for field, content, suffix in (("primary_image", agent, "agent"), ("wrist_image", wrist, "wrist")):
            file = Path(f"{stem}_{suffix}.jpg")
            file.write_bytes(content)
            out[field] = str(file)
        return out

    K = tasks.num_phases(task_id)
    picks = pick_middle([build_row(r, False) for r in by_episode[dev_demo]])
    new_dev, missing_dev = [], []
    for phase in range(1, K + 1):
        if phase in picks:
            new_dev.append(export(picks[phase], "dev"))
        else:
            missing_dev.append({"task_id": task_id, "phase_id": phase, "dev_demo": dev_demo})
    new_dev_geometry = [dict(r, phase_id=r["time_phase_id"], judge_phase_id=r["phase_id"],
                             phase_description=tasks.phase_descriptions(task_id)[r["time_phase_id"] - 1],
                             prompt=tasks.phase_prompt(task_id, r["time_phase_id"])) for r in new_dev]
    new_train_eval = []
    for phase in range(1, K + 1):
        for name in sorted(train_set, key=demo_number):
            phase_rows = [r for r in by_episode[name] if r["phase_id"] == phase]
            if phase_rows:
                new_train_eval.append(export(build_row(phase_rows[len(phase_rows) // 2], False), "train"))
                break
    handle.close()

    def with_origin(rows_, origin):
        return [dict(r, data_origin=origin) for r in rows_]

    def earlier_rows(name):               # the Long base writes dev.jsonl; a stage's data directory writes dev_all.jsonl
        p = base_data / f"{name}_all.jsonl"
        return read_jsonl(p if p.is_file() else base_data / f"{name}.jsonl")

    def keep_origin(rows_):
        return [dict(r, data_origin=r.get("data_origin", "base-run-eval-set")) for r in rows_]

    old = {name: earlier_rows(name) for name in ("dev", "dev_geometry", "train_eval")}
    write_jsonl(output / "dev_all.jsonl", keep_origin(old["dev"]) + with_origin(new_dev, "stage-new-task"))
    write_jsonl(output / "dev_geometry_all.jsonl", keep_origin(old["dev_geometry"]) + with_origin(new_dev_geometry, "stage-new-task"))
    write_jsonl(output / "train_eval_all.jsonl", keep_origin(old["train_eval"]) + with_origin(new_train_eval, "stage-new-task"))
    write_jsonl(output / "train.jsonl", rows)
    for name in ("dev_all", "dev_geometry_all", "train_eval_all"):
        for row in read_jsonl(output / f"{name}.jsonl"):
            for key in ("primary_image", "wrist_image"):
                if not Path(row[key]).is_file():
                    raise FileNotFoundError(row[key])

    cells = Counter(r["phase_id"] for r in rows)
    if set(cells) != set(range(1, K + 1)):
        raise ValueError(f"Dense training rows cover phases {sorted(cells)} of {K}")
    if {r["source_demo"] for r in rows} != train_set:
        raise AssertionError("Dense rows do not cover exactly the training episodes")
    if {r["source_demo"] for r in new_dev} & train_set:
        raise AssertionError("A dev evaluation row comes from a training episode")

    base_prompts = json.loads((base_data / "prompts.json").read_text())
    new_prompts = [{"task_id": task_id, "phase_id": p, "task_description": description, "phase_description": tasks.phase_descriptions(task_id)[p - 1],
                    "prompt": tasks.phase_prompt(task_id, p), "prompt_function": tasks.PROMPT_FUNCTION} for p in range(1, K + 1)]
    prompts = base_prompts + new_prompts
    if len({p["prompt"] for p in prompts}) != len(prompts):
        raise AssertionError("Duplicate prompts")
    write_json(output / "prompts.json", prompts)
    record = union_embeddings(base_data.parent / "text_embeddings" / "text_embeddings.pt", extension_embeddings,
                              [p["prompt"] for p in prompts], embeddings_output)

    old_dev = [dict(e) for e in base_manifest.get("old_dev_episodes", [])]     # earlier stages' dev episodes (stage 2 on)
    old_dev += [{"task_id": int(e["task_id"]), "demo": e["source_demo"]} for e in read_jsonl(base_data / "episodes.jsonl")
                if e["split"] == "dev"]
    if len({(e["task_id"], e["demo"]) for e in old_dev}) != len(old_dev) or {e["task_id"] for e in old_dev} != set(old_tasks):
        raise AssertionError(f"Old dev episodes must be one per old task {old_tasks}: {old_dev}")
    manifest = {
        "kind": f"stage data for the continual joint run ({tasks.NAME}): the NEW task only; old tasks enter only through the frozen teacher",
        "task_suite": tasks.SUITE, "new_task": task_id, "old_tasks": old_tasks, "task_description": description,
        "num_phases": {str(t): tasks.num_phases(t) for t in old_tasks + [task_id]},
        "split_rule": SPLIT_RULE, "source_hdf5": {"path": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns,
                                                  "sha256": sha256_file(path), "demos": len(episodes), "dev_demo": dev_demo,
                                                  "train_demos": len(train_set)},
        "episodes": {"train": len(train_set), "dev": 1}, "train_rows": len(rows), "train_rows_per_phase": dict(sorted(cells.items())),
        "time_phase_cell_counts": dict(sorted(Counter(r["time_phase_id"] for r in rows).items())),
        "dense_agreement_with_time_phase": sum(r["phase_id"] == r["time_phase_id"] for r in rows) / len(rows),
        "dev_rows_new_task": len(new_dev), "dev_missing_cells": missing_dev, "train_eval_rows_new_task": len(new_train_eval),
        "old_dev_episodes": old_dev,
        "phase_label_source": "Qwen3.8-27B v3 few-shot judge, K phases per task, monotone per episode, densified to every frame "
                              "(long_dense/dense_labeled.jsonl, the base run's label file); task labels not inspected visually",
        "dense_labels": str(dense_labels), "dense_labels_sha256": sha256_file(Path(dense_labels)), "dense_rows_task": len(dense),
        "geometry_phase_rule": f"none for {tasks.SHORT}: geometry_phase_id of the evaluation rows = the TIME-BASED phase (prepare_long_data.py)",
        "proprio": "data.synchronized_proprio (obs-based at frame 0), normalized with the FROZEN base normalization (no clipping)",
        "proprio_audit": audit, "normalization_sha256": sha256_file(output / "normalization.json"),
        "normalization_frozen_from": str(base_data / "normalization.json"),
        "base_data": str(base_data), "base_manifest_sha256": sha256_file(base_data / "manifest.json"),
        "base_run": str(base_run), "base_run_normalization_sha256": base_run_json["normalization_sha256"],
        "text_embeddings": {"path": record["output"], "sha256": record["output_sha256"], "status": record["status"]},
        "native_data_dir": str(output / "native"), "phase_texts_sha256": tasks.texts_sha256(),
        "evaluation_only_old_rows": "dev_all / dev_geometry_all / train_eval_all contain the base run's rows for the old tasks "
                                    "(real old-task frames used ONLY to measure retention; never a training input)",
        "limitation": f"Dev is one episode for the new task; there is no test split. Judge labels of task {task_id} are not visually "
                      "reviewed; anchor/image-state agreement is untested.",
        "source_tree_sha256": source_tree_sha256(),
    }
    write_json(output / "manifest.json", manifest)
    write_data_hashes(output)
    print(json.dumps({k: manifest[k] for k in ("episodes", "train_rows", "train_rows_per_phase", "dev_rows_new_task",
                                               "dev_missing_cells", "dense_agreement_with_time_phase")}, indent=1))
    return manifest

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", type=int, required=True)
    parser.add_argument("--source", type=Path, required=True, help="<suite>_regen HDF5 directory")
    parser.add_argument("--dense-labels", type=Path, required=True, help="<prefix>_dense/dense_labeled.jsonl")
    parser.add_argument("--base-data", type=Path, required=True, help="base run data/ (normalization, dev rows, prompts)")
    parser.add_argument("--base-run", type=Path, required=True, help="base run output directory holding run.json")
    parser.add_argument("--extension-embeddings", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--embeddings-output", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.task, args.source, args.dense_labels, args.base_data, args.base_run, args.extension_embeddings, args.output,
            args.embeddings_output)
