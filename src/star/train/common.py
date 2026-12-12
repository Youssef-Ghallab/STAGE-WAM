"""Shared training machinery: latent cache, cell-balanced anchor stream, fp32 master weights + AdamW, warm-up schedule,
checkpoints, fixed-noise denoising evaluation, anchor generation and anchor grids.
"""


import hashlib
import io
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from PIL import Image

from star.model.batches import (
    IMAGE_SIZE,
    make_batch,
    sample_rows,
)

SIGMAS = (0.1, 0.5, 1., 4., 20., 80.)

FINGER_LIMITS = ((0., .04), (-.04, 0.))  # nominal, as in the earlier frame evaluation

def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]

def rank_info():
    return dist.get_rank(), dist.get_world_size()

def log0(message):
    if dist.get_rank() == 0:
        print(message, flush=True)

def pack_hdf5_frame(row, handles):
    """Same packing and resize as pack_images, reading the source JPEG bytes directly."""
    import h5py

    path = row["source_hdf5"]
    if path not in handles:
        handles[path] = h5py.File(path, "r")
    demo = handles[path]["data"][row["source_demo"]]
    video = torch.zeros(3, 33, IMAGE_SIZE, IMAGE_SIZE, dtype=torch.uint8)
    for field, key, first in (("wrist_image", "eye_in_hand_rgb_jpeg", 21), ("primary_image", "agentview_rgb_jpeg", 25)):
        value = demo[f"obs/{key}"][row["source_frame"]]
        content = value if isinstance(value, bytes) else value.tobytes()
        if hashlib.sha256(content).hexdigest() != row[field + "_sha256"]:
            raise ValueError(f"Source JPEG changed: {row['sample_id']} {field}")
        with Image.open(io.BytesIO(content)) as source:
            pixels = np.array(source.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BICUBIC))
        video[:, first:first + 4] = torch.from_numpy(pixels).permute(2, 0, 1)[:, None]
    return video

@torch.no_grad()
def build_latent_cache(model, rows, cache_dir, manifest_hash, encode_batch=8):
    """Each rank encodes rows[rank::world]; shards persist so a retry skips finished work."""
    rank, world = rank_info()
    cache_dir.mkdir(parents=True, exist_ok=True)
    shard_path = cache_dir / f"shard_{rank:02d}_of_{world:02d}.pt"
    indices = list(range(rank, len(rows), world))
    valid = False
    if shard_path.exists():
        meta = torch.load(shard_path, map_location="cpu", weights_only=True, mmap=True)
        valid = meta["manifest_sha256"] == manifest_hash and meta["indices"].tolist() == indices
    if not valid:
        handles, latents, started = {}, [], time.monotonic()
        for start in range(0, len(indices), encode_batch):
            chunk = indices[start:start + encode_batch]
            video = torch.stack([pack_hdf5_frame(rows[index], handles) for index in chunk])
            latent = model.encode(video.to(**model.tensor_kwargs) / 127.5 - 1).float()
            if tuple(latent.shape[1:3]) != (16, 9) or not torch.isfinite(latent).all():
                raise ValueError(f"Bad latent batch {tuple(latent.shape)}")
            latents.append(latent.to(dtype=torch.bfloat16).cpu())
            if rank == 0 and (start // encode_batch) % 50 == 0:
                print(f"[latent-cache] rank0 {start + len(chunk)}/{len(indices)} "
                      f"{time.monotonic() - started:.0f}s", flush=True)
        for handle in handles.values():
            handle.close()
        temporary = shard_path.with_suffix(".tmp")
        torch.save({"manifest_sha256": manifest_hash, "indices": torch.tensor(indices),
                    "latents": torch.cat(latents)}, temporary)
        temporary.replace(shard_path)
    dist.barrier()
    shards = [torch.load(cache_dir / f"shard_{r:02d}_of_{world:02d}.pt", map_location="cpu",
                         weights_only=True, mmap=True) for r in range(world)]
    for r, shard in enumerate(shards):
        if shard["manifest_sha256"] != manifest_hash or shard["indices"].tolist() != list(range(r, len(rows), world)):
            raise ValueError(f"Latent shard {r} does not match the manifest")
    return ShardedLatents(shards, len(rows))

class ShardedLatents:
    """Row i lives in shard i % world at offset i // world; tensors stay memory-mapped."""

    def __init__(self, shards, size):
        self.shards, self.size, self.world = [shard["latents"] for shard in shards], size, len(shards)

    def __len__(self):
        return self.size

    def __getitem__(self, indices):
        return torch.stack([self.shards[i % self.world][i // self.world] for i in indices])

def cell_balanced_stream(rows, seed):
    """Cycle shuffled passes over the 25 cells; within a cell, cycle shuffled passes over rows."""
    generator = torch.Generator().manual_seed(seed)
    cells = sorted({(row["task_id"], row["phase_id"]) for row in rows})
    members = {cell: [i for i, row in enumerate(rows) if (row["task_id"], row["phase_id"]) == cell] for cell in cells}
    queues = {cell: [] for cell in cells}
    while True:
        for c in torch.randperm(len(cells), generator=generator).tolist():
            cell = cells[c]
            if not queues[cell]:
                queues[cell] = [members[cell][i] for i in torch.randperm(len(members[cell]), generator=generator).tolist()]
            yield queues[cell].pop()

def load_net_checkpoint(model, path):
    """Load a saved net_bf16.pt into a load_full_model() instance; keys and shapes must match exactly."""
    # Checkpoints written before 2026-09-25 20:00 store torch.__version__ as a TorchVersion in their run metadata.
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        payload = torch.load(path, map_location="cpu", weights_only=True)
    state, expected = payload["net"], model.net.state_dict()
    if set(state) != set(expected):
        raise ValueError(f"Checkpoint keys differ: {sorted(set(state) ^ set(expected))[:10]}")
    for name, value in state.items():
        if value.shape != expected[name].shape or (value.is_floating_point() and not torch.isfinite(value).all()):
            raise ValueError(f"Invalid checkpoint tensor: {name}")
    model.net.load_state_dict(state)
    return payload["step"], payload.get("run", {})

class MasterWeights:
    """fp32 master params/grads for bf16 model params; bf16 grads are folded in and freed per backward."""

    def __init__(self, model, lr):
        self.params = [p for p in model.net.parameters() if p.requires_grad]
        self.masters = [p.detach().float().clone() for p in self.params]
        for master in self.masters:
            master.grad = torch.zeros_like(master)
        for param, master in zip(self.params, self.masters):
            param.register_post_accumulate_grad_hook(self._fold(master))
        self.optimizer = torch.optim.AdamW(self.masters, lr=lr, weight_decay=0, foreach=True)
        # Materialize AdamW state now so the memory probe includes it (state is exactly the lazy default).
        for master in self.masters:
            self.optimizer.state[master] = {"step": torch.tensor(0.), "exp_avg": torch.zeros_like(master),
                                            "exp_avg_sq": torch.zeros_like(master)}

    @staticmethod
    def _fold(master):
        def hook(param):
            master.grad.add_(param.grad)
            param.grad = None
        return hook

    def zero_grad(self):
        for master in self.masters:
            master.grad.zero_()

    def all_reduce_mean(self, bucket_elements=64 * 1024 * 1024):
        world = dist.get_world_size()
        if world == 1:
            return
        bucket = []
        def flush():
            flat = torch.cat([g.flatten() for g in bucket])
            dist.all_reduce(flat)
            flat /= world
            offset = 0
            for g in bucket:
                g.copy_(flat[offset:offset + g.numel()].view_as(g))
                offset += g.numel()
            bucket.clear()
        size = 0
        for master in self.masters:
            bucket.append(master.grad)
            size += master.grad.numel()
            if size >= bucket_elements:
                flush()
                size = 0
        if bucket:
            flush()

    def step(self, lr, clip=1.):
        norm = torch.nn.utils.clip_grad_norm_(self.masters, clip, error_if_nonfinite=True)
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        self.optimizer.step()
        with torch.no_grad():
            for param, master in zip(self.params, self.masters):
                param.copy_(master)
        return float(norm)

    def checksum(self):
        with torch.no_grad():
            return float(sum(p.float().sum() for p in self.params[::7]))

def lr_at(step, peak, warmup, origin=0):
    """Linear warm-up over `warmup` steps counted from `origin` (0 for a fresh run, the start step of an extension)."""
    return peak * min(1., (step - origin) / warmup) if warmup else peak

def parse_task_groups(spec):
    """'0-4,5-8' -> {'tasks0-4': {0..4}, 'tasks5-8': {5..8}}; a single id 'N' is accepted for a group of one task."""
    groups = {}
    for part in filter(None, (spec or "").split(",")):
        low, _, high = part.partition("-")
        groups[f"tasks{part}"] = set(range(int(low), int(high or low) + 1))
    return groups

def group_means(records, groups, sigmas):
    """Mean of each loss/mse key over the records of each task group, per split and sigma (same naming as evaluate_denoising)."""
    means = {}
    for name, tasks in groups.items():
        for split in sorted({r["split"] for r in records}):
            for sigma in sigmas:
                selected = [r for r in records if r["split"] == split and r["sigma"] == sigma and r["task_id"] in tasks]
                if selected:
                    for key in ("loss", "proprio_mse", "wrist_mse", "primary_mse"):
                        means[f"eval/{split}_{name}/{key}@sigma{sigma:g}"] = float(np.mean([r[key] for r in selected]))
    return means

def install_low_noise(model):
    """Wrap the native sigma draw; replacements apply only while model._low_noise_override is set (training microbatches)."""
    original = model.draw_training_sigma_and_epsilon

    def draw(shape, condition):
        sigma, epsilon = original(shape, condition)
        override = getattr(model, "_low_noise_override", None)
        if override is not None:
            mask, values = override
            if mask.numel() != sigma.shape[0]:
                raise ValueError("Low-noise override does not match the microbatch")
            view = (-1,) + (1,) * (sigma.dim() - 1)
            sigma = torch.where(mask.to(sigma.device).reshape(view), values.to(sigma.device, sigma.dtype).reshape(view), sigma)
        return sigma, epsilon

    model.draw_training_sigma_and_epsilon = draw
    model._low_noise_override = None

def save_master_checkpoint(master, path, step):
    """fp32 masters + AdamW state: everything a resume needs beyond the bf16 net."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save({"masters": [m.detach().cpu() for m in master.masters],
                "optimizer": master.optimizer.state_dict(), "step": step}, temporary)
    temporary.replace(path)

def load_master_checkpoint(master, path):
    """Restore masters and AdamW state, then copy masters into the bf16 params. Returns the saved step."""
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    saved = payload["masters"]
    if len(saved) != len(master.masters) or any(a.shape != b.shape for a, b in zip(saved, master.masters)):
        raise ValueError("Master checkpoint does not match the model's trainable parameters")
    with torch.no_grad():
        for current, value in zip(master.masters, saved):
            current.copy_(value.to(device=current.device, dtype=torch.float32))
        for param, current in zip(master.params, master.masters):
            param.copy_(current)
    master.optimizer.load_state_dict(payload["optimizer"])
    return int(payload["step"])

def fast_forward(stream, count):
    """Advance a deterministic index stream past examples already consumed."""
    for _ in range(count):
        next(stream)
    return stream

def microbatch_loss(model, rows, indices, latents, proprio, embeddings, step, override=None):
    batch = make_batch(torch.cat([embeddings[rows[i]["prompt"]] for i in indices]),
                       clean_latents=latents[indices], proprio=proprio[indices])
    model._low_noise_override = override
    try:
        output, loss = model.training_step(batch, step, include_ewc_penalty=False)
    finally:
        model._low_noise_override = None
    if not torch.isfinite(loss):
        raise FloatingPointError(f"Nonfinite loss at step {step}")
    sigma = output["sigma"].detach().float().flatten()
    stats = {"loss": float(loss.detach()), **{key: float(value.detach()) for key, value in output.items()
                                              if key in ("anchor/proprio_mse", "anchor/wrist_mse", "anchor/agentview_mse")},
             "sigma_sum": float(sigma.sum()), "sigma_below1": float((sigma < 1).sum()), "sigma_count": sigma.numel()}
    return loss, stats

def fixed_noise(row, split, latent_shape):
    # Keyed by the frame's geometry phase so that re-labelled copies of a row (e.g. dev_judge) get the same noise.
    phase = row.get("geometry_phase_id", row["phase_id"])
    seed = 777 + row["task_id"] * 10 + phase + (1000 if split.startswith("dev") else 0) + 17 * row["source_frame"]
    return torch.randn(latent_shape, generator=torch.Generator().manual_seed(seed))

@torch.no_grad()
def evaluate_denoising(model, eval_sets, embeddings, sigmas):
    """Fixed epsilon per row, reused across sigmas and checkpoints: paired denoising error, not generation quality."""
    from star.train.replay_eval import replay_evaluation_inputs

    rank, world = rank_info()
    model.eval()
    records = []
    for split, (rows, latents) in eval_sets.items():
        for index in range(rank, len(rows), world):
            row, latent = rows[index], latents[index:index + 1]
            epsilon = fixed_noise(row, split, latent.shape)
            proprio = torch.tensor([row["proprio_normalized"]], dtype=torch.float32)
            for sigma in sigmas:
                batch = make_batch(embeddings[row["prompt"]], clean_latents=latent, proprio=proprio)
                with replay_evaluation_inputs(model, {"epsilon": epsilon, "sigma": torch.tensor([[sigma]])}):
                    output, loss = model.training_step(batch, -1, include_ewc_penalty=False)
                prediction, clean = output["model_pred"].x0, output["x0"]
                records.append({"split": split, "sample_id": row["sample_id"], "task_id": row["task_id"],
                                "phase_id": row["phase_id"], "sigma": sigma, "loss": float(loss),
                                **{f"{name}_mse": float((prediction[:, :, slot] - clean[:, :, slot]).float().square().mean())
                                   for name, slot in (("proprio", 5), ("wrist", 6), ("primary", 7))}})
    gathered = [None] * world
    dist.all_gather_object(gathered, records)
    records = [record for part in gathered for record in part]
    means = {}
    for split in eval_sets:
        for sigma in sigmas:
            selected = [r for r in records if r["split"] == split and r["sigma"] == sigma]
            for key in ("loss", "proprio_mse", "wrist_mse", "primary_mse"):
                means[f"eval/{split}/{key}@sigma{sigma:g}"] = float(np.mean([r[key] for r in selected]))
    return records, means

def anchor_validity(record):
    raw = np.asarray(record["proprio_raw"], dtype=float)
    finger_excess = max(max(lo - raw[i], raw[i] - hi, 0.) for i, (lo, hi) in enumerate(FINGER_LIMITS))
    return {"finite": bool(np.isfinite(raw).all()), "raw_quaternion_norm": record["raw_quaternion_norm"],
            "finger_limit_excess_m": float(finger_excess)}

@torch.no_grad()
def generate(model, prompts, seeds, embeddings, blank, normalization, output, step, denoising_steps):
    rank, world = rank_info()
    jobs = [(prompt, seed) for seed in seeds for prompt in prompts]
    mine = jobs[rank::world]
    records = []
    for seed in seeds:
        rows = [prompt for prompt, s in mine if s == seed]
        if rows:
            records += sample_rows(model, rows, embeddings, blank, normalization,
                                   output / "generation" / f"rank{rank:02d}" / f"seed{seed}", step, seed, denoising_steps)
    gathered = [None] * world
    dist.all_gather_object(gathered, records)
    records = sorted((r for part in gathered for r in part), key=lambda r: (r["task_id"], r["phase_id"], r["seed"]))
    if len(records) != len(jobs):
        raise AssertionError(f"Expected {len(jobs)} anchors, gathered {len(records)}")
    for record in records:
        record.update(anchor_validity(record))
    return records

def task_grid(records, references, task_id, seeds, path, num_phases=5):
    """Rows: phases 1..num_phases (5 for Goal and Object). Columns: real dev reference (agent, wrist), then agent/wrist per seed."""
    from PIL import ImageDraw

    tile, label = IMAGE_SIZE, 22
    columns = 2 + 2 * len(seeds)
    canvas = Image.new("RGB", (columns * tile, label + num_phases * tile), "white")
    draw = ImageDraw.Draw(canvas)
    headers = ["real dev agent", "real dev wrist"] + [f"seed{s} {v}" for s in seeds for v in ("agent", "wrist")]
    for c, text in enumerate(headers):
        draw.text((c * tile + 4, 4), text, fill="black")
    for p in range(1, num_phases + 1):
        y = label + (p - 1) * tile
        images = [references[(task_id, p)]["primary_image"], references[(task_id, p)]["wrist_image"]]
        for seed in seeds:
            record = next(r for r in records if (r["task_id"], r["phase_id"], r["seed"]) == (task_id, p, seed))
            images += [record["primary_image"], record["wrist_image"]]
        for c, image_path in enumerate(images):
            with Image.open(image_path) as image:
                canvas.paste(image.convert("RGB").resize((tile, tile)), (c * tile, y))
        draw.text((4, y + 4), f"phase {p}", fill="yellow")
    canvas.save(path, quality=92)
    return path
