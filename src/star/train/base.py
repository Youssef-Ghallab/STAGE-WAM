"""Stage 0: joint training of one Cosmos Policy model on LIBERO-Long tasks 0-5 from the video checkpoint.

Equal thirds of policy, world-model and text-only anchor microbatches (star.train.transitions); the value slot is predicted
but never supervised.
  init    the Cosmos-Predict2-2B-Video2World checkpoint (model-480p-16fps.pt), loaded with an explicit key map: every net
          parameter/buffer must be present with the same shape; only TransformerEngine `_extra_state` entries may be dropped.
          Report: <output>/init_load_report.json.
  split   one dev episode per task (lowest demo number % 10 == 5 present); every other demo of tasks 0-5 trains. The split
          comes from <data-root>/episodes.jsonl (star.data.base) for native transitions AND anchors.
  stats   native normalization fitted on the training episodes only: <data-root>/native holds symlinks to the six task HDF5
          files plus that dataset_statistics.json, byte-identical to the anchor normalization.json.
  anchors one cell per task x phase (8 phases for the two-object tasks, 6 otherwise), monotone judge labels; dev evaluation on
          frames of the held-out episodes.
  optim   AdamW on fp32 master weights sharded across ranks (ZeRO-1, star.train.sharded_master), lr 1e-4, weight decay 0.
Launch with torchrun, one process per GPU (scripts/base_train.sh).
"""

import argparse
import json
import math
import os
import random
import time
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.distributed as dist

from star import tasks
from star.model.batches import (
    IMAGE_SIZE,
    noise_metadata,
    pack_images,
    sha256,
    write_json,
)
from star.train.common import (
    SIGMAS,
    build_latent_cache,
    cell_balanced_stream,
    evaluate_denoising,
    fast_forward,
    generate,
    log0,
    lr_at,
    rank_info,
    read_rows,
    task_grid,
)
from star.train.sharded_master import ShardedMasterWeights
from star.train.transitions import (
    CONDITIONING,
    FRAME_WEIGHTS,
    KINDS,
    T5_PATH,
    TransitionBatches,
    anchor_loss,
    evaluate_transitions,
    microbatch_schedule,
    seed_worker,
    select_eval_transitions,
    transition_loss,
)
from star.utils import source_tree_sha256

TASK_IDS = (0, 1, 2, 3, 4, 5)

SUITE = tasks.SUITE
num_phases = tasks.num_phases

STAT_KEYS = ("proprio_min", "proprio_max", "actions_min", "actions_max")

_RUN_OUTPUT = None

def map_video_checkpoint(net_state, checkpoint):
    """Map a Cosmos-Predict2 `net.*` state dict onto model.net. Returns (state for load_state_dict(strict=True), report).

    Strict except for TransformerEngine `_extra_state` entries the ROCm net does not have (TE is not installed here):
    any other unexpected key, any missing key or any shape mismatch raises.
    """
    foreign = sorted(k for k in checkpoint if not k.startswith("net."))
    if foreign:
        raise ValueError(f"Checkpoint holds non-net keys: {foreign[:10]}")
    stripped = {k[len("net."):]: v for k, v in checkpoint.items()}
    expected = set(net_state)
    missing = sorted(expected - set(stripped))
    unexpected = sorted(set(stripped) - expected)
    dropped = [k for k in unexpected if k.endswith("._extra_state")]
    other = [k for k in unexpected if not k.endswith("._extra_state")]
    shapes = [(k, tuple(stripped[k].shape), tuple(net_state[k].shape)) for k in sorted(expected & set(stripped))
              if tuple(stripped[k].shape) != tuple(net_state[k].shape)]
    if missing or other or shapes:
        raise ValueError(f"Video checkpoint does not map onto the policy net: missing {missing[:10]}, "
                         f"unexpected {other[:10]}, shape mismatches {shapes[:10]}")
    dtypes = {}
    for key in expected:
        name = f"{stripped[key].dtype}->{net_state[key].dtype}"
        dtypes[name] = dtypes.get(name, 0) + 1
    report = {"checkpoint_keys": len(checkpoint), "net_keys": len(expected), "loaded_keys": len(expected),
              "missing_keys": missing, "unexpected_keys_other": other,
              "dropped_te_extra_state_keys": len(dropped), "dropped_examples": dropped[:5],
              "dropped_rule": "TransformerEngine *._extra_state (FP8 metadata); this ROCm net has no TE modules",
              "shape_mismatches": shapes, "dtype_pairs": dtypes,
              "ema_note": "the checkpoint holds only net.* (no net_ema.*), so the upstream load_ema_to_reg flag has no effect",
              "counter_buffers": {k: int(stripped[k].item()) for k in ("accum_video_sample_counter",
                                                                       "accum_image_sample_counter", "accum_iteration")
                                  if k in stripped}}
    return {k: stripped[k] for k in expected}, report


def load_scratch_model(checkpoint, seed, output):
    """full_train.load_full_model() with the weights replaced by an explicit strict load of the video checkpoint."""
    from cosmos_policy._src.predict2.utils.model_loader import (
        load_model_from_checkpoint,
    )

    overrides = [
        "model._target_=star.model.anchor_model.CosmosPolicyAnchorVideo2WorldModel",
        "model.config.fsdp_shard_size=1", "model.config.ema.enabled=False",
        "model.config.use_lora=False", "model.config.loss_scale=1", "model.config.loss_reduce=mean",
        "model.config.net.dropout=0", "trainer.cudnn.benchmark=False",
        "trainer.callbacks.compile_tokenizer.enabled=False",
        "model.config.sde.hybrid_sigma_distribution=True",
        "model.config.sde.p_mean=1.3862943611198906", "model.config.sde.p_std=1.2",
        "model.config.sde.uniform_lower=1.0", "model.config.sde.uniform_upper=85.0",
    ]
    model, config = load_model_from_checkpoint(
        experiment_name="cosmos_predict2_2b_480p_libero_base_stage_inference_only",
        s3_checkpoint_dir=str(checkpoint), config_file="cosmos_policy/config/config.py",
        instantiate_ema=False, load_ema_to_reg=False, enable_fsdp=False, skip_load_model=True,
        experiment_opts=overrides, seed=seed,
    )
    if model.config.state_t != 9 or model.config.use_flowunipc_scheduler:
        raise ValueError("Requires the Predict2/T5 nine-slot sigma sampler")
    if type(model).__name__ != "CosmosPolicyAnchorVideo2WorldModel":
        raise TypeError("Anchor-specific isolation model was not instantiated")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    mapped, report = map_video_checkpoint(model.net.state_dict(), state)
    model.net.load_state_dict(mapped, strict=True)
    current = model.net.state_dict()
    differing = [k for k, v in mapped.items() if not torch.equal(current[k].detach().cpu(), v.to(current[k].dtype))]
    if differing:
        raise AssertionError(f"Loaded net differs from the checkpoint: {differing[:5]}")
    report.update(verified_equal_after_load=len(mapped), checkpoint=str(Path(checkpoint).resolve()),
                  dtype_casts=sum(v.dtype != current[k].dtype for k, v in mapped.items()))
    del state, mapped, current
    model.requires_grad_(False)
    model.net.requires_grad_(True)
    model.eval().cuda()
    for embedder in model.conditioner.embedders.values():
        embedder.dropout_rate = 0
    if any("lora_" in name for name, _ in model.net.named_parameters()):
        raise AssertionError("Full fine-tuning must not contain LoRA parameters")
    if dist.get_rank() == 0:
        write_json(output / "resolved_config.json", config.to_dict())
        write_json(output / "init_load_report.json", report)
    return model, report


# ----------------------------------------------------------------------------- value samples (optional)


def read_split(data_root):
    """{(task_id, demo): 'train'|'dev'} from episodes.jsonl; exactly one dev episode per task."""
    episodes = read_rows(Path(data_root) / "episodes.jsonl")
    split = {(e["task_id"], e["source_demo"]): e["split"] for e in episodes}
    if len(split) != len(episodes) or set(split.values()) != {"train", "dev"}:
        raise ValueError("episodes.jsonl must list each episode once with split train or dev")
    for task in TASK_IDS:
        if sum(1 for (t, _), s in split.items() if t == task and s == "dev") != 1:
            raise ValueError(f"Task {task} must have exactly one dev episode")
    return split

def split_native_dataset(split_map, split, task_ids, use_image_aug, data_dir, t5_path=T5_PATH):
    """Native LIBERODataset (base-stage settings) restricted to one split of split_map; order re-derived and checked.

    Same as joint_train.split_libero_dataset except that the episode split comes from the manifest, and that the data
    dir must already hold dataset_statistics(.json, _post_norm.json) so the loader never computes statistics itself.
    """
    from cosmos_policy.config.experiment.libero_task_constants import get_replay_tasks
    from cosmos_policy.datasets.dataset_utils import (
        get_hdf5_files,
        instruction_from_hdf5_filename,
    )
    from cosmos_policy.datasets.libero_dataset import LIBERODataset

    for name in ("dataset_statistics.json", "dataset_statistics_post_norm.json"):
        if not (Path(data_dir) / name).is_file():
            raise FileNotFoundError(f"{data_dir}/{name} must exist (otherwise the native loader recomputes it from all demos)")
    instructions = get_replay_tasks(SUITE, list(task_ids))
    dataset = LIBERODataset(
        data_dir=str(data_dir), current_tasks_ids=instructions, t5_text_embeddings_path=str(t5_path), chunk_size=16,
        use_image_aug=use_image_aug, use_stronger_image_aug=use_image_aug, use_wrist_images=True,
        use_third_person_images=True, use_proprio=True, normalize_proprio=True, normalize_actions=True,
        num_duplicates_per_image=4, rollout_data_dir="", demonstration_sampling_prob=1.0,
        success_rollout_sampling_prob=1.0, return_value_function_returns=True, gamma=0.99)
    files = [f for f in get_hdf5_files(str(data_dir)) if instruction_from_hdf5_filename(f) in dataset.current_tasks_ids]
    if os.environ.get("DEBUGGING", "False").lower() == "true":
        files = files[:1]
    order = []
    for path in files:
        with h5py.File(path, "r") as handle:
            for key in sorted(handle["data"].keys(), key=lambda k: int(k.split("_")[1])):
                order.append((path, key, len(handle[f"data/{key}/actions"])))
    if len(order) != dataset.num_episodes or sorted(dataset.data) != list(range(dataset.num_episodes)):
        raise AssertionError(f"Episode order mismatch: {len(order)} HDF5 demos vs {dataset.num_episodes} loaded")
    task_of = {instruction: task for task, instruction in zip(task_ids, instructions)}
    kept, episodes = {}, []
    for (path, key, steps), index in zip(order, range(dataset.num_episodes)):
        episode = dataset.data[index]
        if episode["num_steps"] != steps or episode["command"] != instruction_from_hdf5_filename(path):
            raise AssertionError(f"Loaded episode {index} does not match {path}:{key}")
        task = task_of[episode["command"]]
        if (task, key) not in split_map:
            raise AssertionError(f"Episode {task}/{key} is not in the split manifest")
        if split_map[(task, key)] == split:
            kept[len(kept)] = episode
            episodes.append({"task_id": task, "demo": key, "file": str(path), "num_steps": steps})
    loaded_tasks = {task_of[instruction_from_hdf5_filename(f)] for f in files}
    expected = {k for k, v in split_map.items() if v == split and k[0] in loaded_tasks}
    if {(e["task_id"], e["demo"]) for e in episodes} != expected:
        raise AssertionError(f"Native {split} episodes differ from the split manifest")
    dataset.data = kept
    dataset.num_episodes = len(kept)
    dataset.num_steps = sum(episode["num_steps"] for episode in kept.values())
    dataset._build_step_index_mapping()
    dataset._calculate_epoch_structure()
    if len(dataset) != dataset.num_steps:
        raise AssertionError("Demo-only dataset length must equal its number of steps")
    dataset.split_episodes = episodes
    dataset.split_name = split
    return dataset

def check_native_normalization(dataset, normalization_path):
    """The native loader used the run's own statistics file, byte-identical to the anchor normalization."""
    stats_path = Path(dataset.data_dir) / "dataset_statistics.json"
    if sha256(stats_path) != sha256(normalization_path):
        raise AssertionError("Native dataset_statistics.json differs from the anchor normalization.json")
    cached = json.loads(stats_path.read_text())
    for key in STAT_KEYS:
        if not np.array_equal(np.asarray(dataset.dataset_stats[key], dtype=float), np.asarray(cached[key], dtype=float)):
            raise AssertionError(f"Native {key} was not loaded from {stats_path}")
    return sha256(stats_path)

def build_eval_transitions(path, split_map, task_ids, per_task, data_dir):
    """Rank 0 builds (and caches) the fixed dev transitions from the held-out episodes; no augmentation."""
    if path.exists():
        return torch.load(path, map_location="cpu", weights_only=False)
    dataset = split_native_dataset(split_map, "dev", task_ids, use_image_aug=False, data_dir=data_dir)
    rows = select_eval_transitions(dataset, per_task)
    samples = []
    for row in rows:
        sample = torch.utils.data.default_collate([dataset[row["global_index"]]])
        samples.append({"meta": row, "sample": {k: v for k, v in sample.items() if isinstance(v, torch.Tensor)}})
    payload = {"episodes": dataset.split_episodes, "rows": [s["meta"] for s in samples], "samples": samples}
    torch.save(payload, path.with_suffix(".tmp"))
    path.with_suffix(".tmp").replace(path)
    return payload

def references_with_fallback(dev_rows, train_eval_rows):
    """Grid references: dev rows, and a training frame for cells the single dev episode never reaches."""
    references, fallback = {}, []
    for row in dev_rows:
        references.setdefault((row["task_id"], row["phase_id"]), row)
    for row in train_eval_rows:
        cell = (row["task_id"], row["phase_id"])
        if cell not in references:
            references[cell] = row
            fallback.append(list(cell))
    return references, fallback

def main():
    global _RUN_OUTPUT
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", type=Path, required=True, help="star.data.base output")
    parser.add_argument("--text-embeddings", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True, help="Cosmos-Predict2-2B-Video2World model-480p-16fps.pt")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=1563)
    parser.add_argument("--effective-batch-size", type=int, default=1920)
    parser.add_argument("--microbatch-size", type=int, default=8)
    parser.add_argument("--mix", default="anchor=1,policy=1,world=1")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--warmup-steps", type=int, default=20)
    parser.add_argument("--eval-every", type=int, default=200)
    parser.add_argument("--save-every", type=int, default=200)
    parser.add_argument("--save-optimizer-every", type=int, default=200)
    parser.add_argument("--eval-transitions-per-task", type=int, default=20)
    parser.add_argument("--loader-workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--denoising-steps", type=int, default=35)
    parser.add_argument("--sample-seeds", default="0,1")
    parser.add_argument("--max-train-rows", type=int, default=0, help="Debug only")
    parser.add_argument("--max-eval-rows", type=int, default=0, help="Debug only")
    parser.add_argument("--max-prompts", type=int, default=0, help="Debug only")
    parser.add_argument("--wandb-project", help="log to Weights & Biases (off when unset)")
    parser.add_argument("--wandb-entity")
    parser.add_argument("--wandb-name")
    parser.add_argument("--resume-from", type=Path)
    parser.add_argument("--latent-cache", type=Path)
    parser.add_argument("--eval-cache", type=Path, help="Cached dev transitions (built by rank 0 if missing)")
    args = parser.parse_args()
    mix = {kind: int(share) for kind, share in (item.split("=") for item in args.mix.split(","))}
    if set(mix) != set(KINDS) or any(v < 0 for v in mix.values()) or not any(mix.values()):
        raise ValueError(f"--mix must give non-negative integer shares for {KINDS}")
    kinds = KINDS
    sample_seeds = [int(s) for s in args.sample_seeds.split(",")]
    if args.save_optimizer_every % args.save_every:
        parser.error("--save-optimizer-every must be a multiple of --save-every")

    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl", timeout=timedelta(minutes=90))
    rank, world = rank_info()
    probe = torch.ones(1, device="cuda")
    dist.all_reduce(probe)
    if int(probe) != world:
        raise RuntimeError("Collective check failed")
    if args.effective_batch_size % (world * args.microbatch_size):
        raise ValueError("Effective batch must split into whole microbatches on every rank")
    per_rank = args.effective_batch_size // world
    accumulation = per_rank // args.microbatch_size
    schedule = microbatch_schedule(mix, accumulation)
    anchors_per_rank = schedule.count("anchor") * args.microbatch_size
    output = args.output
    if rank == 0:
        output.mkdir(parents=True, exist_ok=True)
        if (output / "run.json").exists() and json.loads((output / "run.json").read_text()).get("steps_completed", 0):
            raise FileExistsError("Output already holds a trained run; use a new directory")
    dist.barrier()
    _RUN_OUTPUT = output
    (output / f"rank{rank:02d}").mkdir(exist_ok=True)
    write_json(output / f"rank{rank:02d}" / "runtime.json", {
        "rank": rank, "world": world, "device": torch.cuda.get_device_name(local_rank), "host": os.uname().nodename,
        "masks": {k: os.environ.get(k) for k in ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES",
                                                 "SLURM_JOB_GPUS")}})

    # Data: split, anchors, evaluation rows, prompts.
    data_root = args.data_root
    data_info = json.loads((data_root / "manifest.json").read_text())
    if tuple(int(t) for t in data_info["task_ids"]) != TASK_IDS:
        raise ValueError(f"{data_root} is not the tasks 0-5 base data")
    split_map = read_split(data_root)
    train_episodes = {k for k, v in split_map.items() if v == "train"}
    dev_episodes = {k for k, v in split_map.items() if v == "dev"}
    train_manifest = data_root / "train.jsonl"
    rows = read_rows(train_manifest)
    if args.max_train_rows:
        by_cell = {}
        for i, row in enumerate(rows):
            by_cell.setdefault((row["task_id"], row["phase_id"]), []).append(i)
        keep = sorted(i for members in by_cell.values() for i in members[:max(1, args.max_train_rows // len(by_cell))])
        rows = [rows[i] for i in keep]
    expected_cells = {(t, p) for t in TASK_IDS for p in range(1, num_phases(t) + 1)}
    if {(r["task_id"], r["phase_id"]) for r in rows} != expected_cells:
        raise ValueError(f"Anchor training rows must cover all {len(expected_cells)} task/phase cells")
    all_dev_rows = read_rows(data_root / "dev.jsonl")
    dev_rows, dev_geometry = all_dev_rows, read_rows(data_root / "dev_geometry.jsonl")
    train_eval_rows = read_rows(data_root / "train_eval.jsonl")
    anchor_episodes = {(r["task_id"], r["source_demo"]) for r in rows}
    if any(r["split"] != "train" for r in rows) or not anchor_episodes <= train_episodes:
        raise AssertionError("An anchor training row is not from a training episode")
    if not args.max_train_rows and anchor_episodes != train_episodes:
        raise AssertionError("Anchor rows do not cover exactly the training episodes")
    if {(r["task_id"], r["source_demo"]) for r in dev_rows + dev_geometry} - dev_episodes:
        raise AssertionError("A dev evaluation row is not from a dev episode")
    if {(r["task_id"], r["source_demo"]) for r in train_eval_rows} - train_episodes:
        raise AssertionError("A train evaluation row is not from a training episode")
    normalization_path = data_root / "normalization.json"
    normalization = json.loads(normalization_path.read_text())
    prompts = [{k: p[k] for k in ("task_id", "task_description", "phase_id", "phase_description", "prompt")}
               for p in json.loads((data_root / "prompts.json").read_text())]
    dev_reference, reference_fallback = references_with_fallback(all_dev_rows, train_eval_rows)
    if args.max_eval_rows:
        train_eval_rows, dev_rows, dev_geometry = (train_eval_rows[:args.max_eval_rows], dev_rows[:args.max_eval_rows],
                                                   dev_geometry[:args.max_eval_rows])
    if args.max_prompts:
        prompts = prompts[:args.max_prompts]
    text_cache = torch.load(args.text_embeddings, map_location="cpu", weights_only=True)
    embeddings = text_cache["embeddings"]
    needed = {r["prompt"] for r in rows + dev_rows + dev_geometry + train_eval_rows} | {p["prompt"] for p in prompts}
    if text_cache["encoder"] != "google-t5/t5-11b" or not needed <= set(embeddings):
        raise ValueError("Anchor prompts must all be in the T5-11B cache")
    record_path = args.text_embeddings.with_name("text_embeddings_record.json")
    text_record = json.loads(record_path.read_text())
    if text_record.get("status") not in ("verified", "cross_checked") or text_record.get("output_sha256") != sha256(args.text_embeddings):
        raise ValueError(f"{record_path} does not certify this embedding file")

    # Policy / world-model data: native dataset over the run's own data dir, training episodes only.
    native_dir = data_root / "native"
    transitions = split_native_dataset(split_map, "train", TASK_IDS, use_image_aug=True, data_dir=native_dir)
    statistics_sha = check_native_normalization(transitions, normalization_path)
    native_train = {(e["task_id"], e["demo"]) for e in transitions.split_episodes}
    if native_train != train_episodes or native_train & dev_episodes:
        raise AssertionError("Native training episodes differ from the split manifest or overlap dev")
    if not args.max_train_rows and native_train != anchor_episodes:
        raise AssertionError("Native and anchor training episodes differ")
    episodes_per_task = {t: sum(e["task_id"] == t for e in transitions.split_episodes) for t in TASK_IDS}

    checkpoint_sha = [sha256(args.checkpoint) if rank == 0 else None]
    dist.broadcast_object_list(checkpoint_sha, src=0)
    run = {"backbone": "Cosmos-Predict2-2B / T5", "objective": "joint policy + world model + text-only anchors, from the "
           "video-pretrained checkpoint (no LIBERO exposure)",
           "trainable": "all transformer (model.net) parameters; tokenizer and text encoder frozen; no LoRA",
           "mix": mix, "microbatch_schedule_per_rank": schedule, "value_loss_weight": 0.0,
           "anchor_loss_frame_scale": 1, "frame_weights": {k: {str(f): w for f, w in v.items()} for k, v in FRAME_WEIGHTS.items()},
           "conditioning_frames": {k: list(v) for k, v in CONDITIONING.items()},
           "init_checkpoint": str(args.checkpoint.resolve()), "checkpoint_sha256": checkpoint_sha[0],
           "split_rule": data_info["split_rule"], "split_sha256": sha256(data_root / "episodes.jsonl"),
           "dev_episodes": sorted(f"{tasks.EPISODE_PREFIX}_{t}/{d}" for t, d in dev_episodes), "test_split": "none",
           "anchor_train_manifest_sha256": sha256(train_manifest), "anchor_training_rows": len(rows),
           "phase_labels": data_info["phase_label_source"], "anchor_dev_rows": len(dev_rows),
           "anchor_dev_missing_cells": data_info["dev_missing_cells"], "grid_reference_fallback_cells": reference_fallback,
           "normalization_sha256": sha256(normalization_path), "native_data_dir": str(native_dir),
           "native_statistics_sha256": statistics_sha, "text_embeddings_sha256": sha256(args.text_embeddings),
           "native_settings": "base-stage LIBERODataset: chunk 16, image augmentation (stronger) on, wrist + third-person + "
                              "proprio, 4 duplicates per image, gamma 0.99, demos only (no rollouts)",
           "native_proprio_note": "native loader reads robot_states directly, including the pre-settle frame 0 (as in base "
                                  "training); anchors use the observation-based reconstruction; both use the same min/max",
           "transition_tasks": list(TASK_IDS), "transition_train_episodes": episodes_per_task,
           "transition_train_steps": transitions.num_steps, "world_size": world,
           "effective_batch_size": args.effective_batch_size, "per_rank_batch": per_rank,
           "microbatch_size": args.microbatch_size, "accumulation_steps": accumulation,
           "examples_per_step": {kind: schedule.count(kind) * args.microbatch_size * world for kind in kinds},
           "optimizer": {"type": "AdamW on fp32 master weights", "lr": args.lr, "warmup_steps": args.warmup_steps,
                         "schedule": "linear warmup from 0, then constant", "weight_decay": 0, "grad_clip": 1.0,
                         "state_sharding": f"ZeRO-1 over {world} ranks (sharded_master.ShardedMasterWeights)"},
           "heldout_limitation": data_info["base_lineage_limitation"],
           "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
           "torch": str(torch.__version__), "hip": torch.version.hip, "cuda": torch.version.cuda,
           "source_tree_sha256": source_tree_sha256(),
           "status": "initializing", "steps_completed": 0}
    if rank == 0:
        write_json(output / "run.json", run)

    torch.manual_seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    random.seed(args.seed + rank)
    model, init_report = load_scratch_model(args.checkpoint, args.seed, output)
    model.value_loss_weight = 0.0
    model.anchor_loss_frame_scale = 1
    run.update(noise_metadata(model), scaling=model.config.scaling, init_load=init_report,
               trainable_parameters=sum(p.numel() for p in model.net.parameters() if p.requires_grad))

    run["status"] = "caching"
    if rank == 0:
        write_json(output / "run.json", run)
    latents = build_latent_cache(model, rows, args.latent_cache or (output / "latent_cache"),
                                 sha256(train_manifest) + f":{len(rows)}")
    proprio = torch.tensor([row["proprio_normalized"] for row in rows], dtype=torch.float32)
    blank = model.encode(torch.full((1, 3, 33, IMAGE_SIZE, IMAGE_SIZE), -1., **model.tensor_kwargs)).float()
    latent_shape = tuple(blank.shape)
    eval_sets = {}
    for split, eval_rows in (("train", train_eval_rows), ("dev", dev_rows), ("dev_geometry", dev_geometry)):
        encoded = [model.encode(pack_images(r)[None].to(**model.tensor_kwargs) / 127.5 - 1).float().to(torch.bfloat16).cpu()
                   for r in eval_rows]
        eval_sets[split] = (eval_rows, torch.cat(encoded))
    eval_cache = args.eval_cache or (output / "eval_transitions.pt")
    if rank == 0:
        build_eval_transitions(eval_cache, split_map, TASK_IDS, args.eval_transitions_per_task, native_dir)
    dist.barrier()
    eval_payload = torch.load(eval_cache, map_location="cpu", weights_only=False)
    eval_transitions = eval_payload["samples"]
    if {(e["task_id"], e["demo"]) for e in eval_payload["episodes"]} != dev_episodes:
        raise AssertionError("Evaluation transitions must come from exactly the dev episodes")
    run.update(eval_transitions=len(eval_transitions), eval_transition_episodes=len(eval_payload["episodes"]),
               eval_transitions_sha256=sha256(eval_cache))

    wandb_run = None
    if rank == 0 and args.wandb_project:
        import wandb
        wandb_run = wandb.init(project=args.wandb_project, entity=args.wandb_entity, name=args.wandb_name,
                               dir=str(output), config=run, job_type="base-stage")
        run["wandb"] = {"mode": os.environ.get("WANDB_MODE", "online"), "id": wandb_run.id, "project": args.wandb_project}
        wandb_run.define_metric("step")
        wandb_run.define_metric("*", step_metric="step")

    master = ShardedMasterWeights(model, args.lr)
    start_step = 0
    if args.resume_from:
        with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
            saved_net = torch.load(args.resume_from / "net_bf16.pt", map_location="cpu", weights_only=True, mmap=True)
        saved_run = saved_net.get("run", {})
        for key in ("anchor_train_manifest_sha256", "effective_batch_size", "mix", "microbatch_schedule_per_rank",
                    "value_loss_weight", "transition_tasks", "native_statistics_sha256", "checkpoint_sha256",
                    "split_sha256", "normalization_sha256", "text_embeddings_sha256", "optimizer"):
            if saved_run.get(key) != run[key]:
                raise ValueError(f"Cannot resume: {key} differs ({saved_run.get(key)} vs {run[key]})")
        if saved_run.get("args", {}).get("seed") != args.seed:
            raise ValueError("Cannot resume: data-order seed differs")
        start_step = master.load_checkpoint(args.resume_from / "master_fp32_and_optimizer.pt")
        if start_step != saved_net["step"] or start_step >= args.steps:
            raise ValueError(f"Resume step {start_step} vs net step {saved_net['step']} / target {args.steps}")
        if rank == 0:
            params = dict(model.net.named_parameters())
            mismatched = [k for k, v in saved_net["net"].items() if k in params and not torch.equal(params[k].detach().cpu(), v)]
            if mismatched:
                raise AssertionError(f"Restored bf16 net differs from net_bf16.pt: {mismatched[:5]}")
        torch.manual_seed(args.seed + rank + 7919 * start_step)
        np.random.seed(args.seed + rank + 7919 * start_step)
        random.seed(args.seed + rank + 7919 * start_step)
        run.update(resumed_from=str(args.resume_from.resolve()), resume_step=start_step)
        log0(f"[base-train] resumed from step {start_step}")
        del saved_net
    sums = [None] * world
    dist.all_gather_object(sums, master.checksum())
    if len(set(sums)) != 1:
        raise AssertionError(f"Replicas differ after initialisation: {sums}")
    run["initial_replica_checksum"] = sums[0]

    def checkpoint_eval(step):
        run.update(status="evaluating", evaluation_step=step)
        if rank == 0:
            write_json(output / "run.json", run)
        records, means = evaluate_denoising(model, eval_sets, embeddings, SIGMAS)
        transition_records, transition_means = evaluate_transitions(model, eval_transitions, latent_shape)
        anchors = generate(model, prompts, sample_seeds, embeddings, blank, normalization, output, step, args.denoising_steps)
        if rank == 0:
            destination = output / "evaluations" / f"step_{step:06d}"
            destination.mkdir(parents=True, exist_ok=True)
            write_json(destination / "denoising.json", {"kind": "fixed-noise paired anchor denoising; not generation quality",
                                                        "records": records, "means": means})
            write_json(destination / "transitions.json", {
                "kind": "fixed-noise paired denoising on dev transitions of the held-out episodes (no augmentation); "
                        "policy mode, world mode with recorded and with within-task cyclic shuffled actions; value is "
                        "predicted but untrained",
                "records": transition_records, "means": transition_means})
            write_json(destination / "anchors.json", {"kind": "task/phase-only generation; unreviewed", "anchors": anchors})
            summary = {"anchors/count": len(anchors),
                       "anchors/finite_rate": float(np.mean([a["finite"] for a in anchors])),
                       "anchors/raw_quat_norm_mean": float(np.mean([a["raw_quaternion_norm"] for a in anchors])),
                       "anchors/finger_limit_violation_rate": float(np.mean([a["finger_limit_excess_m"] > 3e-4 for a in anchors]))}
            grids = {}
            for task_id in sorted({a["task_id"] for a in anchors}):
                k = num_phases(task_id)
                if all((task_id, p) in dev_reference for p in range(1, k + 1)) and \
                        len([a for a in anchors if a["task_id"] == task_id]) == k * len(sample_seeds):
                    grids[task_id] = task_grid(anchors, dev_reference, task_id, sample_seeds,
                                               destination / f"task_{task_id}_grid.jpg", num_phases=k)
            if wandb_run is not None:
                import wandb
                wandb_run.log({"step": step, **means, **transition_means, **summary,
                               **{f"generation/task_{t}": wandb.Image(str(p)) for t, p in grids.items()}})
            run.update(latest_evaluation={**means, **transition_means, **summary}, last_evaluated_step=step)
            write_json(output / "run.json", run)
        dist.barrier()

    if not start_step:
        checkpoint_eval(0)
    anchors_per_step = anchors_per_rank * world
    stream = fast_forward(cell_balanced_stream(rows, args.seed), start_step * anchors_per_step)
    loader = torch.utils.data.DataLoader(
        transitions, batch_sampler=TransitionBatches(len(transitions), args.microbatch_size, schedule, start_step,
                                                     args.steps, args.seed, rank),
        num_workers=args.loader_workers, worker_init_fn=seed_worker, prefetch_factor=4 if args.loader_workers else None,
        persistent_workers=False, pin_memory=True)
    batches = iter(loader)
    started = time.monotonic()
    compositions = {}
    with (output / "metrics.jsonl").open("a") if rank == 0 else nullcontext() as metrics_file:
        for step in range(start_step + 1, args.steps + 1):
            tick = time.monotonic()
            global_anchor = [next(stream) for _ in range(anchors_per_step)]
            mine = iter(global_anchor[rank * anchors_per_rank:(rank + 1) * anchors_per_rank])
            model.net.train()
            master.zero_grad()
            totals, wait = {}, 0.
            for kind in schedule:
                check = step == start_step + 1 and kind not in compositions
                if kind == "anchor":
                    chunk = [next(mine) for _ in range(args.microbatch_size)]
                    loss, stats, composition = anchor_loss(model, rows, chunk, latents, proprio, embeddings, step, check)
                else:
                    before = time.monotonic()
                    sample = next(batches)
                    wait += time.monotonic() - before
                    loss, stats, composition = transition_loss(model, sample, kind, step, check)
                if composition is not None:
                    compositions[kind] = composition
                (loss / accumulation).backward()
                stats[f"{kind}/count"] = 1
                for key, value in stats.items():
                    totals[key] = totals.get(key, 0.) + value
            keys = sorted(totals)
            reduced = torch.tensor([totals[k] for k in keys], device="cuda", dtype=torch.float64)
            dist.all_reduce(reduced)
            totals = dict(zip(keys, reduced.tolist()))
            master.all_reduce_mean()
            lr = lr_at(step, args.lr, args.warmup_steps)
            grad_norm = master.step(lr)
            if not math.isfinite(grad_norm) or grad_norm == 0:
                raise RuntimeError(f"Invalid gradient norm {grad_norm} at step {step}")
            metrics = {"step": step, "train/grad_norm_preclip": grad_norm, "train/lr": lr,
                       "perf/seconds_per_step": time.monotonic() - tick, "perf/loader_wait_seconds_rank": wait,
                       "perf/peak_reserved_gb_rank0": torch.cuda.max_memory_reserved() / 1e9,
                       "train/examples_seen": step * args.effective_batch_size}
            for kind in kinds:
                count = totals.get(f"{kind}/count", 0)
                for key, value in totals.items():
                    if key.startswith(f"{kind}/") and not key.endswith(("/count", "/sigma_sum", "/sigma_count")):
                        metrics[f"train/{key}"] = value / count
                if f"{kind}/sigma_count" in totals:
                    metrics[f"train/{kind}/sigma_mean"] = totals[f"{kind}/sigma_sum"] / totals[f"{kind}/sigma_count"]
                metrics[f"train/{kind}/examples_seen"] = step * schedule.count(kind) * args.microbatch_size * world
            if rank == 0:
                if step == start_step + 1:
                    run["loss_composition_check"] = compositions
                    log0("[base-train] loss composition verified: " + json.dumps(compositions))
                metrics_file.write(json.dumps(metrics) + "\n")
                metrics_file.flush()
                if wandb_run is not None:
                    wandb_run.log(metrics)
                print("[base-train] " + json.dumps(metrics), flush=True)
                run.update(status="training", steps_completed=step, latest_metrics=metrics,
                           training_seconds=time.monotonic() - started)
                write_json(output / "run.json", run)
            if step % args.save_every == 0 or step == args.steps:
                sums = [None] * world
                dist.all_gather_object(sums, master.checksum())
                if len(set(sums)) != 1:
                    raise AssertionError(f"Replicas diverged at step {step}: {sums}")
                save_optimizer = step == args.steps or step % args.save_optimizer_every == 0
                sharded_payload = master.full_state(step) if save_optimizer else None   # collective
                if rank == 0:
                    destination = output / "checkpoints" / f"step_{step:06d}"
                    destination.mkdir(parents=True, exist_ok=True)
                    torch.save({"net": {k: v.detach().cpu() for k, v in model.net.state_dict().items()},
                                "step": step, "run": run}, destination / "net_bf16.pt.tmp")
                    (destination / "net_bf16.pt.tmp").replace(destination / "net_bf16.pt")
                    if save_optimizer:
                        temporary = destination / "master_fp32_and_optimizer.pt.tmp"
                        torch.save(sharded_payload, temporary)
                        temporary.replace(destination / "master_fp32_and_optimizer.pt")
                        previous = run.get("latest_master_checkpoint")
                        if previous and Path(previous["path"]).exists() and step != args.steps:
                            Path(previous["path"]).unlink()
                        if step != args.steps:
                            run["latest_master_checkpoint"] = {"step": step,
                                                               "path": str(destination / "master_fp32_and_optimizer.pt")}
                    run.setdefault("checkpoints", []).append(str(destination / "net_bf16.pt"))
                    run.setdefault("replica_checksums", []).append({"step": step, "checksum": sums[0]})
                    write_json(output / "run.json", run)
                dist.barrier()
            if step % args.eval_every == 0 or step == args.steps:
                checkpoint_eval(step)
    if rank == 0:
        run.update(status="complete", elapsed_seconds=time.monotonic() - started)
        write_json(output / "run.json", run)
        write_json(output / "summary.json", run)
        if wandb_run is not None:
            wandb_run.finish()
    dist.barrier()
    dist.destroy_process_group()

if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        if _RUN_OUTPUT is not None and (not dist.is_initialized() or dist.get_rank() == 0):
            path = _RUN_OUTPUT / "run.json"
            failed = json.loads(path.read_text()) if path.exists() else {}
            if failed.get("status") != "complete":
                failed.update(status="failed", error_type=type(error).__name__, error=str(error)[:2000])
                write_json(path, failed)
        raise
