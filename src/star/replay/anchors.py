"""Teacher anchors for a continual stage: text-only anchors of every old task x phase from the frozen previous-stage model.

Two uses of one sampling pass (35 denoiser calls, sigma floor 1, guidance 0, 2ab solver, seeds 1000-1079):
  * the decoded images + generated proprio feed the teacher rollouts (star.replay.rollout_input -> star.replay.rollouts -> star.replay.export),
  * the generated slot-5-7 latents feed anchor distillation in star.train.continual (noised again at training sigmas).
The latents are captured from the very model.generate_samples_from_batch call that sample_rows() decodes, so the pair
(image, latent) is one sample. Nothing is filtered here (invalid samples abort the merge instead of being dropped).

  generate (GPU, torchrun, one process per GPU; resumable per seed):
    python -m torch.distributed.run --standalone --nproc-per-node=8 -m star.replay.anchors generate \
        --net NET_BF16 --video-checkpoint V --data-root STAGE_DATA --text-embeddings E --tasks 0-5 --output DIR
  merge (CPU): python -m star.replay.anchors merge --output DIR --tasks 0-5 --per-task 480
    -> DIR/rank*/anchors.json (all records of that rank), DIR/teacher_anchors.pt, DIR/merge-record.json
  record (CPU): python -m star.replay.anchors record --net NET_BF16 --step N --data-root STAGE_DATA --output teacher-sha256.json
    -> the frozen teacher's sha256; the trainer refuses a --base-net with other bytes
"""

import argparse
import json
import os
import time
from datetime import timedelta
from pathlib import Path

import torch

from star import tasks as long_tasks
from star.train.continual_data import sha256_file


def parse_range(text):
    low, _, high = text.partition("-")
    return list(range(int(low), int(high or low) + 1))

def generate_main(args):
    import torch.distributed as dist

    from star.model.batches import IMAGE_SIZE, sample_rows, write_json
    from star.train.base import load_scratch_model
    from star.train.common import anchor_validity, load_net_checkpoint

    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl", timeout=timedelta(minutes=90))
    rank, world = dist.get_rank(), dist.get_world_size()
    output = args.output
    rank_dir = output / f"rank{rank:02d}"
    rank_dir.mkdir(parents=True, exist_ok=True)
    tasks = parse_range(args.tasks)
    prompts = [{k: p[k] for k in ("task_id", "task_description", "phase_id", "phase_description", "prompt")}
               for p in json.loads((args.data_root / "prompts.json").read_text()) if p["task_id"] in tasks]
    if sorted((p["task_id"], p["phase_id"]) for p in prompts) != sorted(long_tasks.cells(tasks)):
        raise ValueError(f"Expected one prompt per phase of each of tasks {tasks} ({long_tasks.SUITE})")
    normalization = json.loads((args.data_root / "normalization.json").read_text())
    embeddings = torch.load(args.text_embeddings, map_location="cpu", weights_only=True)["embeddings"]
    model, _ = load_scratch_model(args.video_checkpoint, 0, output)
    step, run = load_net_checkpoint(model, args.net)
    model.sde.sigma_min = args.sigma_floor
    blank = model.encode(torch.full((1, 3, 33, IMAGE_SIZE, IMAGE_SIZE), -1., **model.tensor_kwargs)).float()
    captured, original = [], model.generate_samples_from_batch

    def capturing(*a, **k):
        latent = original(*a, **k)
        captured.append(latent.detach()[0, :, 5:8].to(torch.bfloat16).cpu())
        return latent

    model.generate_samples_from_batch = capturing
    seeds = [args.seed_start + i for i in range(args.seeds) if i % world == rank]
    started = time.monotonic()
    for seed in seeds:
        done_json, done_pt = rank_dir / f"records_seed{seed}.json", rank_dir / f"latents_seed{seed}.pt"
        if done_json.exists() and done_pt.exists():
            continue
        captured.clear()
        records = sample_rows(model, prompts, embeddings, blank, normalization, rank_dir / "images", 0, seed, args.calls)
        if len(captured) != len(records):
            raise AssertionError(f"Captured {len(captured)} latents for {len(records)} anchors")
        for record in records:
            record.update(anchor_validity(record))
            if not (record["numeric_valid"] and record["finite"]):
                raise ValueError(f"Invalid anchor {record['sample_id']}")
        torch.save({"sample_ids": [r["sample_id"] for r in records], "slots": torch.stack(captured),
                    "proprio_normalized": torch.tensor([r["proprio_normalized"] for r in records], dtype=torch.float32)},
                   done_pt.with_suffix(".tmp"))
        done_pt.with_suffix(".tmp").replace(done_pt)
        write_json(done_json, {"seed": seed, "anchors": records})
        print(f"[teacher-anchors] rank {rank} seed {seed}: {len(records)} anchors, {time.monotonic() - started:.0f}s", flush=True)
    write_json(rank_dir / "run.json", {"rank": rank, "net": str(args.net.resolve()), "net_step": step,
                                       "net_sha256": sha256_file(args.net), "sigma_floor": args.sigma_floor,
                                       "calls": args.calls, "seeds": seeds, "tasks": tasks, "guidance": 0, "solver": "2ab",
                                       "prompts_file_sha256": sha256_file(args.data_root / "prompts.json"),
                                       "seconds": round(time.monotonic() - started, 1), "status": "complete"})
    dist.barrier()
    dist.destroy_process_group()

def merge_main(args):
    output, tasks = args.output, parse_range(args.tasks)
    per_task = args.per_task
    # --per-task N (LIBERO-Long): every old task keeps N anchors, N / K_t per phase cell (the lowest seeds; generation made enough
    # seeds for the task with the fewest phases); without it every cell keeps all --per-cell anchors (Goal, unchanged)
    keep = None
    if per_task:
        keep = {}
        for t in tasks:
            if per_task % long_tasks.num_phases(t):
                raise ValueError(f"--per-task {per_task} is not divisible by the {long_tasks.num_phases(t)} phases of task {t}")
            keep[t] = per_task // long_tasks.num_phases(t)
    rank_dirs = sorted(output.glob("rank[0-9][0-9]"))
    if not rank_dirs:
        raise FileNotFoundError(f"No rank directories under {output}")
    rows, slots, proprio, seen, per_rank = [], [], [], set(), {}
    runs = [json.loads((d / "run.json").read_text()) for d in rank_dirs]
    if any(r["status"] != "complete" for r in runs) or len({(r["net_sha256"], r["sigma_floor"], r["calls"]) for r in runs}) != 1:
        raise ValueError("Rank runs are incomplete or used different weights / sampler settings")
    for directory in rank_dirs:
        anchors = []
        for path in sorted(directory.glob("records_seed*.json"), key=lambda p: int(p.stem.removeprefix("records_seed"))):
            record = json.loads(path.read_text())
            latent = torch.load(path.with_name(path.name.replace("records_", "latents_").replace(".json", ".pt")),
                                map_location="cpu", weights_only=True)
            if latent["sample_ids"] != [a["sample_id"] for a in record["anchors"]]:
                raise AssertionError(f"{path}: latent and record order differ")
            for index, anchor in enumerate(record["anchors"]):
                if anchor["sample_id"] in seen:
                    raise ValueError(f"Duplicate anchor {anchor['sample_id']}")
                if anchor["task_id"] not in tasks or not (anchor["numeric_valid"] and anchor["finite"]):
                    raise ValueError(f"Unexpected or invalid anchor {anchor['sample_id']}")
                seen.add(anchor["sample_id"])
                rows.append({"sample_id": anchor["sample_id"], "task_id": anchor["task_id"], "phase_id": anchor["phase_id"],
                             "prompt": anchor["prompt"], "task_description": anchor["task_description"],
                             "seed": anchor["seed"], "rank_dir": directory.name})
                slots.append(latent["slots"][index])
                proprio.append(latent["proprio_normalized"][index])
            anchors += record["anchors"]
        (directory / "anchors.json").write_text(json.dumps({"kind": "teacher anchors (task/phase text only)", "anchors": anchors}) + "\n")
        per_rank[directory.name] = len(anchors)
    order = sorted(range(len(rows)), key=lambda i: (rows[i]["task_id"], rows[i]["phase_id"], rows[i]["seed"]))
    dropped = {}
    if keep is not None:
        taken, kept = {}, []
        for i in order:
            cell = (rows[i]["task_id"], rows[i]["phase_id"])
            taken[cell] = taken.get(cell, 0) + 1
            if taken[cell] <= keep[cell[0]]:
                kept.append(i)
            else:
                dropped[f"{cell[0]}:{cell[1]}"] = dropped.get(f"{cell[0]}:{cell[1]}", 0) + 1
        order = kept
        # the per-rank anchors.json files feed anchors_to_rollout_input: rewrite them to the kept anchors only
        kept_ids = {rows[i]["sample_id"] for i in order}
        for directory in rank_dirs:
            payload = json.loads((directory / "anchors.json").read_text())
            payload["anchors"] = [a for a in payload["anchors"] if a["sample_id"] in kept_ids]
            payload["per_task_selection"] = {"per_task": per_task, "per_cell": {str(t): n for t, n in keep.items()}}
            (directory / "anchors.json").write_text(json.dumps(payload) + "\n")
            per_rank[directory.name] = len(payload["anchors"])
    rows = [rows[i] for i in order]
    slots = torch.stack([slots[i] for i in order])
    proprio = torch.stack([proprio[i] for i in order])
    cells = {}
    for row in rows:
        cells[(row["task_id"], row["phase_id"])] = cells.get((row["task_id"], row["phase_id"]), 0) + 1
    expected = {(t, p): (keep[t] if keep is not None else args.per_cell) for (t, p) in long_tasks.cells(tasks)}
    if cells != expected:
        raise ValueError(f"Cells hold {sorted(set(cells.values()))} anchors; expected {sorted(set(expected.values()))} in each of "
                         f"{len(expected)} cells ({long_tasks.SUITE})")
    if not torch.isfinite(slots.float()).all() or not torch.isfinite(proprio).all():
        raise ValueError("Nonfinite anchor latents or proprio")
    meta = {"tasks": tasks, "suite": long_tasks.SUITE, "per_cell": ({str(t): n for t, n in keep.items()} if keep is not None else args.per_cell),
            "per_task_budget": per_task or None, "dropped_extra_seeds": dropped, "anchors": len(rows), "per_task": {str(t): sum(r["task_id"] == t for r in rows) for t in tasks},
            "net_sha256": runs[0]["net_sha256"], "net_step": runs[0]["net_step"], "sigma_floor": runs[0]["sigma_floor"],
            "calls": runs[0]["calls"], "seeds": sorted({r["seed"] for r in rows}), "per_rank": per_rank,
            "protocol": "A5 anchors: text-only, 35 denoiser calls, sigma floor 1, guidance 0, 2ab, seeds shared across prompts",
            "latent_slots": "[N,16,3,28,28] bf16, latent frames 5 (proprio), 6 (wrist), 7 (agent) of the sample that was decoded"}
    path = output / "teacher_anchors.pt"
    torch.save({"rows": rows, "slots": slots, "proprio_normalized": proprio, "meta": meta}, path.with_suffix(".tmp"))
    path.with_suffix(".tmp").replace(path)
    (output / "merge-record.json").write_text(json.dumps({**meta, "output": str(path.resolve()),
                                                          "output_sha256": sha256_file(path)}, indent=2) + "\n")
    print(json.dumps(meta, indent=1))

def record_main(args):
    """teacher-sha256.json: the teacher is the start net, at the expected step and trained with this stage's normalization."""
    from star.utils import write_json
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        payload = torch.load(args.net, map_location="cpu", weights_only=True, mmap=True)
    normalization = sha256_file(args.data_root / "normalization.json")
    if payload["step"] != args.step or payload["run"]["normalization_sha256"] != normalization:
        raise SystemExit(f"{args.net}: step {payload['step']} (expected {args.step}) or normalization differs from {args.data_root}")
    write_json(args.output, {"teacher_net": str(args.net.resolve()), "teacher_net_sha256": sha256_file(args.net), "step": payload["step"],
                             "normalization_sha256": normalization,
                             "note": f"frozen teacher = the start net at step {args.step}; the student starts from the same bytes"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    g = sub.add_parser("generate")
    g.add_argument("--net", type=Path, required=True)
    g.add_argument("--video-checkpoint", type=Path, required=True)
    g.add_argument("--data-root", type=Path, required=True)
    g.add_argument("--text-embeddings", type=Path, required=True)
    g.add_argument("--tasks", default="0-5")
    g.add_argument("--seed-start", type=int, default=1000)
    g.add_argument("--seeds", type=int, default=80)
    g.add_argument("--sigma-floor", type=float, default=1.0)
    g.add_argument("--calls", type=int, default=35)
    g.add_argument("--output", type=Path, required=True)
    m = sub.add_parser("merge")
    m.add_argument("--output", type=Path, required=True)
    m.add_argument("--tasks", default="0-5")
    m.add_argument("--per-cell", type=int, default=80)
    m.add_argument("--per-task", type=int, default=0, help="equal anchors per task, N / K_t per cell (LIBERO-Long); 0 = --per-cell everywhere")
    r = sub.add_parser("record")
    r.add_argument("--net", type=Path, required=True)
    r.add_argument("--step", type=int, required=True)
    r.add_argument("--data-root", type=Path, required=True)
    r.add_argument("--output", type=Path, required=True)
    parsed = parser.parse_args()
    {"generate": generate_main, "merge": merge_main, "record": record_main}[parsed.command](parsed)
