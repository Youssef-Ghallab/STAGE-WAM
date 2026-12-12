"""Anchor batches: packing the nine latent slots, image I/O, noise metadata and prompt-only sampling of anchors."""


import hashlib
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image

INDICES = {
    "current_proprio_latent_idx": 1, "current_wrist_image_latent_idx": 2,
    "current_wrist_image2_latent_idx": -1, "current_image_latent_idx": 3,
    "current_image2_latent_idx": -1, "action_latent_idx": 4,
    "future_proprio_latent_idx": 5, "future_wrist_image_latent_idx": 6,
    "future_wrist_image2_latent_idx": -1, "future_image_latent_idx": 7,
    "future_image2_latent_idx": -1, "value_latent_idx": 8,
}

IMAGE_SIZE = 224

RESTORE_SLOTS = [0, 1, 2, 3, 4, 5, 8]

def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False, default=str) + "\n")
    temporary.replace(path)

def make_batch(embeddings, device="cuda", clean_latents=None, proprio=None):
    """No image/state inputs; optional tensors are exclusively training targets."""
    embeddings = embeddings.reshape(-1, 512, 1024).to(device=device, dtype=torch.bfloat16)
    size = embeddings.shape[0]
    batch = {
        "dataset_name": "video_data",
        "video": torch.zeros((size, 3, 33, IMAGE_SIZE, IMAGE_SIZE), dtype=torch.uint8, device=device),
        "t5_text_embeddings": embeddings,
        "fps": torch.full((size,), 16., dtype=torch.bfloat16, device=device),
        "padding_mask": torch.zeros((size, 1, IMAGE_SIZE, IMAGE_SIZE), dtype=torch.bfloat16, device=device),
        "num_conditional_frames": 4,
        "proprio": torch.zeros(size, 9, device=device),
        "future_proprio": torch.zeros(size, 9, device=device),
        "actions": torch.zeros(size, 16, 7, device=device),
        "value_function_return": torch.zeros(size, device=device),
    }
    for key, value in {**INDICES, "anchor_sample_mask": 1, "rollout_data_mask": 1,
                       "world_model_sample_mask": 1, "value_function_sample_mask": 0}.items():
        batch[key] = torch.full((size,), value, dtype=torch.int64, device=device)
    if clean_latents is not None:
        if proprio is None or tuple(proprio.shape) != (size, 9):
            raise ValueError("Training latents require a synchronized [B,9] target")
        batch["anchor_clean_latents"] = clean_latents.to(device=device)
        batch["future_proprio"] = proprio.to(device=device)
    elif proprio is not None:
        raise ValueError("Proprioception is a training target, never a sampling input")
    return batch

def pack_images(row):
    """The two synchronized target pictures occupy pixel frames 21–28."""
    video = torch.zeros(3, 33, IMAGE_SIZE, IMAGE_SIZE, dtype=torch.uint8)
    for key, first in (("wrist_image", 21), ("primary_image", 25)):
        with Image.open(row[key]) as source:
            pixels = np.array(source.convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BICUBIC))
        video[:, first:first + 4] = torch.from_numpy(pixels).permute(2, 0, 1)[:, None]
    return video

def noise_metadata(model):
    return {
        "training_noise": {
            "hybrid_sigma_distribution": bool(model.sde.hybrid_sigma_distribution),
            "p_mean": float(model.sde.gaussian_dist.mean), "p_std": float(model.sde.gaussian_dist.stdev),
            "uniform_lower": float(model.sde.uniform_lower), "uniform_upper": float(model.sde.uniform_upper),
            "video_multiplier": float(model.video_noise_multiplier),
            "high_sigma_strategy": str(model.config.high_sigma_strategy),
            "per_step_sigma_reduction": "batch mean; exact sampled sigma for batch size 1",
        },
        "sampling_sigma_min": float(model.sde.sigma_min), "sampling_sigma_max": float(model.sde.sigma_max),
    }

def decode_images(model, latents, blank):
    from cosmos_policy.experiments.robot.cosmos_utils import (
        get_future_images_from_generated_samples,
    )

    return get_future_images_from_generated_samples(
        model, latents.clone(), SimpleNamespace(use_wrist_image=True, num_wrist_images=1,
                                              use_third_person_image=True, num_third_person_images=1),
        orig_clean_latent_frames=blank, INDICES_TO_REPLACE=RESTORE_SLOTS,
        future_wrist_image_latent_idx=6, future_wrist_image2_latent_idx=-1,
        future_image_latent_idx=7, future_image2_latent_idx=-1,
    )

def physical_proprio(normalized, normalization):
    low = np.asarray(normalization["proprio_min"], dtype=np.float64)
    high = np.asarray(normalization["proprio_max"], dtype=np.float64)
    return (np.asarray(normalized) + 1) * .5 * (high - low) + low

@torch.inference_mode()
def sample_rows(model, rows, embeddings, blank, normalization, output, step, seed, denoising_steps):
    from cosmos_policy.experiments.robot.cosmos_utils import (
        extract_proprio_from_latent_sequence,
    )

    destination = output / "samples" / f"step_{step:06d}"
    destination.mkdir(parents=True, exist_ok=True)
    model.eval()
    records = []
    for row in rows:
        started = time.monotonic()
        batch = make_batch(embeddings[row["prompt"]])
        latent = model.generate_samples_from_batch(
            batch, n_sample=1, guidance=0, num_steps=denoising_steps, seed=seed,
            solver_option="2ab", is_negative_prompt=False, use_variance_scale=False,
        )
        if not torch.isfinite(latent).all():
            raise FloatingPointError("Nonfinite sampled anchor")
        normalized = extract_proprio_from_latent_sequence(
            latent, proprio_dim=9, proprio_indices=batch["future_proprio_latent_idx"]
        )[0].float().cpu().numpy()
        raw = physical_proprio(normalized, normalization)
        quat_norm = float(np.linalg.norm(raw[5:9]))
        final = raw.copy()
        valid = bool(np.isfinite(raw).all() and quat_norm > 1e-8)
        if valid:
            final[5:9] /= quat_norm
        images = decode_images(model, latent, blank)
        stem = f"task_{row['task_id']}_phase_{row['phase_id']}_seed_{seed}"
        paths = {}
        for key, image_key in (("primary_image", "future_image"), ("wrist_image", "future_wrist_image")):
            path = destination / f"{stem}_{key}.png"
            Image.fromarray(images[image_key][0]).save(path)
            paths[key] = str(path.resolve())
        record = {key: row[key] for key in ("task_id", "task_description", "phase_id", "phase_description", "prompt")}
        record.update(sample_id=f"step{step}_{stem}", **paths, step=step, seed=seed,
                      proprio_raw=raw.tolist(), proprio=final.tolist(), proprio_normalized=normalized.tolist(),
                      quaternion_order="xyzw", raw_quaternion_norm=quat_norm,
                      quaternion_corrected=valid and abs(quat_norm - 1) > 1e-6,
                      numeric_valid=valid, uses_observed_proprio=False, uses_reference_image=False,
                      phase_label_version=row.get("phase_label_version"),
                      generation_seconds=round(time.monotonic() - started, 3),
                      sampling={"steps": denoising_steps, "solver": "2ab", "guidance": 0},
                      acceptance_status="unreviewed", image_size=IMAGE_SIZE)
        records.append(record)
        write_json(destination / "manifest.json", {"samples": records, "step": step,
                   "conditioning": "task description + semantic phase only", "backbone": "Cosmos-Predict2-2B"})
        print(f"[sample] step={step} task={row['task_id']} phase={row['phase_id']}", flush=True)
    return records
