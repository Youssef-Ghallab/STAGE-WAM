"""Policy / world-model / anchor microbatches of the joint objective, their frame weights and the dev-transition evaluation.

Frame weights (loss = mean over the 9 frames of weight x per-frame EDM loss): anchor 1 / 0.5 / 0.5 on proprio / wrist / agent;
policy 1 on frames 4-7 (actions, future proprio / wrist / agent); world 1 on frames 5-7. The value frame is predicted, never supervised.
"""


import math
import random

import numpy as np
import torch
import torch.distributed as dist

from star.model.batches import IMAGE_SIZE, INDICES
from star.paths import T5_PKL
from star.train.common import (
    microbatch_loss,
    rank_info,
)

T5_PATH = T5_PKL

KINDS = ("anchor", "policy", "world")

FRAMES = {"action": 4, "future_proprio": 5, "future_wrist": 6, "future_agent": 7, "value": 8}

FRAME_WEIGHTS = {"policy": {4: 1., 5: 1., 6: 1., 7: 1.}, "world": {5: 1., 6: 1., 7: 1.}, "anchor": {5: 1., 6: .5, 7: .5}}

CONDITIONING = {"policy": (0, 1, 2, 3), "world": (0, 1, 2, 3, 4), "anchor": (0, 1, 2, 3, 4, 8)}

TRANSITION_SIGMAS = (1.0, 4.0, 20.0)

def microbatch_schedule(mix, count):
    """Interleaved list of sample types for `count` microbatches; exact integer counts per type."""
    total = sum(mix.values())
    if count % total:
        raise ValueError(f"{count} microbatches per rank cannot be split exactly by mix {mix}")
    remaining = {kind: count * share // total for kind, share in mix.items() if share}
    schedule = []
    while len(schedule) < count:
        for kind in KINDS:
            if remaining.get(kind, 0):
                schedule.append(kind)
                remaining[kind] -= 1
    return schedule

class TransitionBatches(torch.utils.data.Sampler):
    """Per-step, per-rank, per-microbatch seeded index draws: deterministic and resumable without state."""

    def __init__(self, size, microbatch, schedule, start_step, steps, seed, rank):
        self.size, self.microbatch, self.schedule = size, microbatch, schedule
        self.start_step, self.steps, self.seed, self.rank = start_step, steps, seed, rank

    def indices(self, step, position):
        generator = torch.Generator().manual_seed(self.seed * 1_000_003 + step * 10_007 + self.rank * 101 + position)
        return torch.randint(0, self.size, (self.microbatch,), generator=generator).tolist()

    def __iter__(self):
        for step in range(self.start_step + 1, self.steps + 1):
            for position, kind in enumerate(self.schedule):
                if kind != "anchor":
                    yield self.indices(step, position)

    def __len__(self):
        return (self.steps - self.start_step) * sum(kind != "anchor" for kind in self.schedule)

def seed_worker(worker_id):
    seed = torch.initial_seed() % 2 ** 32
    np.random.seed(seed)
    random.seed(seed)

def transition_batch(sample, kind, device="cuda"):
    """Native sample -> the batch layout the anchor model class already trains on (mixed_train.make_dynamics_batch)."""
    if kind not in ("policy", "world"):
        raise ValueError(kind)
    video = sample["video"]
    size = video.shape[0]
    if video.dtype != torch.uint8 or tuple(video.shape[1:]) != (3, 33, IMAGE_SIZE, IMAGE_SIZE):
        raise ValueError(f"Unexpected native video {video.dtype} {tuple(video.shape)}")
    for name, index in INDICES.items():
        if name in sample and not torch.all(torch.as_tensor(sample[name]) == index):
            raise ValueError(f"Native {name} differs from the nine-slot layout")
    world = int(kind == "world")
    batch = {
        "dataset_name": "video_data", "video": video.to(device),
        "t5_text_embeddings": sample["t5_text_embeddings"].reshape(size, 512, 1024).to(device=device, dtype=torch.bfloat16),
        "fps": torch.full((size,), 16., dtype=torch.bfloat16, device=device),
        "padding_mask": torch.zeros((size, 1, IMAGE_SIZE, IMAGE_SIZE), dtype=torch.bfloat16, device=device),
        "num_conditional_frames": 4,
        "proprio": torch.as_tensor(sample["proprio"]).float().to(device),
        "future_proprio": torch.as_tensor(sample["future_proprio"]).float().to(device),
        "actions": torch.as_tensor(sample["actions"]).float().to(device),
        "value_function_return": torch.as_tensor(sample["value_function_return"]).float().to(device),
    }
    if tuple(batch["actions"].shape) != (size, 16, 7) or tuple(batch["proprio"].shape) != (size, 9):
        raise ValueError("Native sample lacks a complete 16x7 chunk or 9D proprio")
    for key, value in {**INDICES, "anchor_sample_mask": 0, "rollout_data_mask": world, "world_model_sample_mask": world,
                       "value_function_sample_mask": 0}.items():
        batch[key] = torch.full((size,), value, dtype=torch.int64, device=device)
    return batch

def frame_weight_vector(kind, frames=9):
    weights = torch.zeros(frames, dtype=torch.float64)
    for frame, weight in FRAME_WEIGHTS[kind].items():
        weights[frame] = weight
    return weights

def check_loss_composition(output, loss, kind, rtol=2e-3, leak_ratio=1e-3):
    """Conditioning frames carry (numerically) no error and the loss equals the intended per-frame weighted mean.

    Clean frames are restored from ground truth, but bf16 round-trips leave ~1e-6 residues (debug job 222899); a real leak
    would carry error comparable to the supervised frames, so the bound is relative to their mean error.
    """
    per_frame = output["edm_loss_per_frame"].detach().double()
    conditioning = per_frame[:, list(CONDITIONING[kind])].abs().max().item()
    supervised = per_frame[:, list(FRAME_WEIGHTS[kind])].mean().item()
    expected = (per_frame * frame_weight_vector(kind).to(per_frame.device)).mean().item()
    actual = float(loss.detach())
    if conditioning > leak_ratio * supervised:
        raise AssertionError(f"{kind}: conditioning frames carry loss (max {conditioning:.3g} vs supervised mean {supervised:.3g})")
    if not math.isclose(actual, expected, rel_tol=rtol, abs_tol=1e-8):
        raise AssertionError(f"{kind}: loss {actual:.6g} != weighted per-frame mean {expected:.6g}")
    return {"kind": kind, "loss": actual, "expected": expected, "max_conditioning_frame_loss": conditioning,
            "supervised_frame_mean_loss": supervised,
            "per_frame_edm": [float(v) for v in per_frame.mean(0)]}

def frame_metrics(output, prefix):
    error = (output["model_pred"].x0 - output["x0"]).detach().float().square().mean(dim=(1, 3, 4)).mean(0)
    return {f"{prefix}/{name}_mse": float(error[frame]) for name, frame in FRAMES.items()}

def transition_loss(model, sample, kind, step, check=False):
    batch = transition_batch(sample, kind)
    output, loss = model.training_step(batch, step, include_ewc_penalty=False)
    if not torch.isfinite(loss):
        raise FloatingPointError(f"Nonfinite {kind} loss at step {step}")
    composition = check_loss_composition(output, loss, kind) if check else None
    sigma = output["sigma"].detach().float().flatten()
    stats = {f"{kind}/loss": float(loss.detach()), **frame_metrics(output, kind),
             f"{kind}/sigma_sum": float(sigma.sum()), f"{kind}/sigma_count": sigma.numel()}
    return loss, stats, composition

def anchor_loss(model, rows, indices, latents, proprio, embeddings, step, check=False):
    from star.model.batches import make_batch

    if check:
        batch = make_batch(torch.cat([embeddings[rows[i]["prompt"]] for i in indices]),
                           clean_latents=latents[indices], proprio=proprio[indices])
        output, loss = model.training_step(batch, step, include_ewc_penalty=False)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite anchor loss at step {step}")
        composition = check_loss_composition(output, loss, "anchor")
        stats = {"anchor/loss": float(loss.detach()), **{f"anchor/{k.split('/')[1]}": float(v.detach()) for k, v in
                 output.items() if k in ("anchor/proprio_mse", "anchor/wrist_mse", "anchor/agentview_mse")}}
        return loss, stats, composition
    loss, stats = microbatch_loss(model, rows, indices, latents, proprio, embeddings, step)
    return loss, {"anchor/loss": stats["loss"], "anchor/proprio_mse": stats["anchor/proprio_mse"],
                  "anchor/wrist_mse": stats["anchor/wrist_mse"], "anchor/agentview_mse": stats["anchor/agentview_mse"]}, None

def select_eval_transitions(dataset, per_task):
    """Evenly spaced (episode, step) pairs per task, fixed by episode order; returns global step indices."""
    lookup = {value: key for key, value in dataset._step_to_episode_map.items()}
    chosen = []
    by_task = {}
    for index, episode in enumerate(dataset.split_episodes):
        by_task.setdefault(episode["task_id"], []).append(index)
    for task, episodes in sorted(by_task.items()):
        per_episode = math.ceil(per_task / len(episodes))
        picks = []
        for index in episodes:
            steps = dataset.data[index]["num_steps"]
            picks += [(index, int(round((k + 0.5) * steps / per_episode))) for k in range(per_episode)]
        for index, step in picks[:per_task]:
            chosen.append({"task_id": task, "episode_index": index, "demo": dataset.split_episodes[index]["demo"],
                           "step": min(step, dataset.data[index]["num_steps"] - 1),
                           "global_index": lookup[(index, min(step, dataset.data[index]["num_steps"] - 1))]})
    return chosen

def transition_noise(meta, latent_shape):
    seed = 424242 + meta["task_id"] * 100_003 + int(meta["demo"].split("_")[1]) * 1_009 + meta["step"]
    return torch.randn(latent_shape, generator=torch.Generator().manual_seed(seed))

@torch.no_grad()
def evaluate_transitions(model, samples, latent_shape, sigmas=TRANSITION_SIGMAS):
    """Fixed-noise paired denoising on dev transitions: policy mode, world mode with recorded and with shuffled actions."""
    from star.train.replay_eval import replay_evaluation_inputs

    rank, world = rank_info()
    model.eval()
    tasks = [s["meta"]["task_id"] for s in samples]
    permutation = list(range(len(samples)))
    for task in sorted(set(tasks)):
        members = [i for i, t in enumerate(tasks) if t == task]
        for first, second in zip(members, members[1:] + members[:1]):
            permutation[first] = second
    records = []
    for index in range(rank, len(samples), world):
        meta, sample = samples[index]["meta"], samples[index]["sample"]
        epsilon = transition_noise(meta, latent_shape)
        for condition in ("policy", "world", "world_shuffled_actions"):
            batch = transition_batch(sample, "policy" if condition == "policy" else "world")
            if condition == "world_shuffled_actions":
                batch["actions"] = samples[permutation[index]]["sample"]["actions"].float().cuda()
            for sigma in sigmas:
                with replay_evaluation_inputs(model, {"epsilon": epsilon, "sigma": torch.tensor([[sigma]])}):
                    output, loss = model.training_step(batch, -1, include_ewc_penalty=False)
                error = (output["model_pred"].x0 - output["x0"]).float().square().mean(dim=(1, 3, 4))[0]
                records.append({"condition": condition, "sigma": sigma, "task_id": meta["task_id"], "demo": meta["demo"],
                                "step": meta["step"], "loss": float(loss),
                                **{f"{name}_mse": float(error[frame]) for name, frame in FRAMES.items()}})
    gathered = [None] * world
    dist.all_gather_object(gathered, records)
    records = [record for part in gathered for record in part]
    means = {}
    for condition in ("policy", "world", "world_shuffled_actions"):
        for sigma in sigmas:
            selected = [r for r in records if r["condition"] == condition and r["sigma"] == sigma]
            for name in FRAMES:
                means[f"eval_transitions/{condition}/{name}_mse@sigma{sigma:g}"] = float(np.mean([r[f"{name}_mse"] for r in selected]))
    for sigma in sigmas:
        gap = [means[f"eval_transitions/world_shuffled_actions/{n}_mse@sigma{sigma:g}"] -
               means[f"eval_transitions/world/{n}_mse@sigma{sigma:g}"] for n in ("future_proprio", "future_wrist", "future_agent")]
        means[f"eval_transitions/action_use_gap_future@sigma{sigma:g}"] = float(np.mean(gap))
    return records, means
