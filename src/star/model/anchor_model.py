"""Cosmos Policy model with text-only anchor samples: proprio / wrist / agent slots generated from the task + phase prompt
(every other slot held constant), next to the native policy and world-model samples. Instantiated through the config override
model._target_=star.model.anchor_model.CosmosPolicyAnchorVideo2WorldModel.
"""

import torch
from cosmos_policy.models.policy_video2world_model import CosmosPolicyVideo2WorldModel


def anchor_targets(sample_mask, target_indices, num_frames):
    """Return the three generated modality positions for each anchor row."""
    sample_mask = sample_mask.bool()
    if target_indices.shape != (len(sample_mask), 3):
        raise ValueError("Anchor targets must contain proprioception and two views")
    selected = target_indices[sample_mask]
    if torch.any((selected < 0) | (selected >= num_frames)):
        raise ValueError("Anchor target indices are outside the latent sequence")
    if torch.any(selected.sort(dim=1).values.diff(dim=1) == 0):
        raise ValueError("Anchor targets must occupy three different latent frames")
    frames = torch.arange(num_frames, device=sample_mask.device)
    return (frames[None, :, None] == target_indices[:, None, :]).any(dim=-1) & sample_mask[:, None]


def anchor_condition(latents, gt_frames, input_mask, sample_mask, target_indices):
    """Clean conditioning contains constants only; target latents remain noisy."""
    targets = anchor_targets(sample_mask, target_indices, latents.shape[2])
    rows = sample_mask.bool()[:, None, None, None, None]
    target_frames = targets[:, None, :, None, None]
    latents = torch.where(rows & ~target_frames, 0, latents)
    gt_frames = torch.where(rows, 0, gt_frames)
    input_mask = torch.where(rows, (~target_frames).to(input_mask.dtype), input_mask)
    return latents, gt_frames, input_mask


def anchor_objective(policy_loss, edm_loss, sample_mask, target_indices, frame_scale=None):
    """L = proprio + (wrist + agent)/2; average within each latent modality.

    frame_scale None multiplies by the number of latent frames (the anchor-only runs); 1 keeps the native per-frame
    scale, where every supervised frame of a policy or world-model sample also counts 1/T in the mean.
    """
    targets = anchor_targets(sample_mask, target_indices, edm_loss.shape[2])
    weights = torch.zeros_like(targets, dtype=edm_loss.dtype)
    weights.scatter_(1, target_indices, weights.new_tensor([1, .5, .5]).expand(len(weights), -1))
    scale = edm_loss.shape[2] if frame_scale is None else frame_scale
    anchor_loss = edm_loss * weights[:, None, :, None, None] * scale
    return torch.where(sample_mask.bool()[:, None, None, None, None], anchor_loss, policy_loss)


def value_frame_weights(value_indices, rows, weight, num_frames, device=None, dtype=torch.float32):
    """[B, T] loss weights: 1 everywhere except `weight` on the value frame of the selected rows."""
    weights = torch.ones(len(rows), num_frames, device=device, dtype=dtype)
    selected = torch.nonzero(rows.bool(), as_tuple=False).squeeze(-1)
    weights[selected, value_indices.to(selected.device)[selected]] = weight
    return weights


class CosmosPolicyAnchorVideo2WorldModel(CosmosPolicyVideo2WorldModel):
    # Set by the trainers (star.train.base, star.train.continual).
    anchor_loss_frame_scale = None  # None: anchor loss x T (anchor-only scale); 1: native per-frame scale
    value_loss_weight = 1.0         # loss weight on the value frame of every non-anchor row

    @staticmethod
    def _target_indices(data_batch):
        return torch.stack(
            [data_batch[name] for name in (
                "future_proprio_latent_idx", "future_wrist_image_latent_idx", "future_image_latent_idx"
            )],
            dim=1,
        )

    def get_data_and_condition(self, data_batch):
        if "anchor_clean_latents" in data_batch:
            if not data_batch["anchor_sample_mask"].bool().all():
                raise ValueError("Cached anchor latents require an all-anchor batch")
            raw = data_batch[self.input_data_key]
            latents = data_batch["anchor_clean_latents"].float().clone()
            condition = self.conditioner(data_batch).set_video_condition(
                gt_frames=latents.clone(), random_min_num_conditional_frames=0,
                random_max_num_conditional_frames=0, num_conditional_frames=0,
            )
        else:
            raw, latents, condition = super().get_data_and_condition(data_batch)
        if "anchor_sample_mask" in data_batch:
            latents, condition.gt_frames, condition.condition_video_input_mask_B_C_T_H_W = anchor_condition(
                latents,
                condition.gt_frames,
                condition.condition_video_input_mask_B_C_T_H_W,
                data_batch["anchor_sample_mask"],
                self._target_indices(data_batch),
            )
        return raw, latents, condition

    def training_step(self, data_batch, iteration, *, include_ewc_penalty=True):
        self._anchor_sample_mask = data_batch.get("anchor_sample_mask")
        try:
            output, loss = super().training_step(data_batch, iteration, include_ewc_penalty=include_ewc_penalty)
        finally:
            self._anchor_sample_mask = None
        if iteration != getattr(self, "_anchor_last_log_iteration", None):
            self._anchor_last_log_iteration = iteration
            if not torch.distributed.is_initialized() or torch.distributed.get_rank() == 0:
                metrics = {key: float(value) for key, value in output.items() if key.startswith("anchor/")}
                print(f"[anchor-objective] iteration={iteration} rank0_microbatch={metrics}", flush=True)
        return output, loss

    def compute_loss_with_epsilon_and_sigma(self, *args, **kwargs):
        sample_mask = getattr(self, "_anchor_sample_mask", None)
        if sample_mask is not None:
            # The parent reinjects numeric modalities after condition construction.
            # Remove non-target values here as well, preventing noisy side channels.
            for key in ("action_chunk", "proprio", "value_function_return"):
                value = kwargs[key]
                rows = sample_mask.bool().reshape((-1,) + (1,) * (value.ndim - 1))
                kwargs[key] = torch.where(rows, 0, value)
        output, policy_loss, mse, edm = super().compute_loss_with_epsilon_and_sigma(*args, **kwargs)
        if self.value_loss_weight != 1:
            # The native mask_value_prediction_loss_for_policy_prediction flag builds a mask that is never applied
            # (policy_text2world_model.py applies final_mask only for other flags), so the value frame is weighted here.
            rows = (torch.ones(policy_loss.shape[0], dtype=torch.bool, device=policy_loss.device)
                    if sample_mask is None else ~sample_mask.bool())
            weights = value_frame_weights(kwargs["value_indices"], rows, self.value_loss_weight, policy_loss.shape[2],
                                          policy_loss.device, policy_loss.dtype)
            policy_loss = policy_loss * weights[:, None, :, None, None]
        if sample_mask is None:
            return output, policy_loss, mse, edm
        target_indices = torch.stack([
            kwargs["future_proprio_indices"], kwargs["future_wrist_image_indices"], kwargs["future_image_indices"]
        ], dim=1)
        loss = anchor_objective(policy_loss, edm, sample_mask, target_indices, self.anchor_loss_frame_scale)
        sample_mask = sample_mask.bool()
        per_sample = loss.detach().mean(dim=(1, 2, 3, 4)) * self.loss_scale
        if self.loss_reduce == "sum":
            per_sample = per_sample * loss.shape[1]
        output["anchor/fraction"] = sample_mask.float().mean()
        for name, rows in (("anchor", sample_mask), ("wam", ~sample_mask)):
            output[f"anchor/{name}_loss"] = (per_sample * rows).sum() / rows.sum().clamp_min(1)
        frame_mse = mse.detach().mean(dim=(1, 3, 4))
        for column, name in enumerate(("proprio_mse", "wrist_mse", "agentview_mse")):
            values = frame_mse.gather(1, target_indices[:, column:column + 1]).squeeze(1)
            output[f"anchor/{name}"] = (values * sample_mask).sum() / sample_mask.sum().clamp_min(1)
        return output, loss, mse, edm

    def get_x0_fn_from_batch(
        self, data_batch, guidance=1.5, is_negative_prompt=False, skip_vae_encoding=False,
        previous_generated_latent=None, return_orig_clean_latent_frames=False,
    ):
        sample_mask = data_batch.get("anchor_sample_mask")
        if sample_mask is None or not sample_mask.bool().any():
            return super().get_x0_fn_from_batch(
                data_batch, guidance, is_negative_prompt, skip_vae_encoding,
                previous_generated_latent, return_orig_clean_latent_frames,
            )
        if not sample_mask.bool().all() or skip_vae_encoding or previous_generated_latent is not None:
            raise ValueError("Standalone anchor inference requires an all-anchor batch without a previous latent")
        if is_negative_prompt:
            raise ValueError("Standalone anchors use task/progress conditioning without a negative prompt")
        data_batch = dict(data_batch)
        # Training targets must never be usable through this public sampling path.
        data_batch.pop("anchor_clean_latents", None)
        video = data_batch[self.input_data_key]
        data_batch[self.input_data_key] = torch.full_like(video, -1 if video.is_floating_point() else 0)
        _, _, condition = self.get_data_and_condition(data_batch)

        def x0_fn(noise_x, sigma):
            return self.denoise(noise_x, sigma, condition).x0

        if return_orig_clean_latent_frames:
            return x0_fn, condition.orig_gt_frames
        return x0_fn
