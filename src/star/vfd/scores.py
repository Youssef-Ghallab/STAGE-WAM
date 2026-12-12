"""Velocity-field disagreement (VFD) between the frozen teacher and the student on held-out teacher anchors.

Both models see the same conditioning (generated anchor images + proprio + the task instruction, as in the rollouts) and the same
initial noise, and run the policy's own 5-step action sampler. Two-path scheme of cosmos_policy/uncertainty/dropout_vfd.py: each model
owns a path and both velocity fields are evaluated on the owner's state (EDM sigma -> clean time t = 1/(1+sigma); clean-directed velocity
u = x0_pred - eps_pred; the 16x7 action chunk extracted from the action latent). Records vel[owner, model, step, 16, 7] per anchor.
--mode pair: teacher and student; --mode floor: the teacher twice with two noise draws (its own noise level).

  python -m star.vfd.scores --mode pair --anchors VFD/dev_input --teacher T/model.pt --student S/model.pt --stats normalization.json \
      --t5 t5_embeddings.pkl --out pair_0.npz --shard 0 --num-shards 8
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image


def record_two_path(x, sigma, denoisers, action_latent_idx, action_shape, num_steps, sigma_min):
    """Copy of dropout_vfd._two_expert_vfd_summary's path logic that keeps the per-step action velocities."""
    from cosmos_policy._src.imaginaire.modules.res_sampler import get_rev_ts
    from cosmos_policy.uncertainty import dropout_vfd as dv

    sigma_max = float(sigma.float().mean().item())
    sigmas = get_rev_ts(sigma_min, sigma_max, num_steps - 1, ts_order=7).to(x.device)
    times = dv.edm_sigma_to_clean_time(sigmas).float()
    trajectories = [x.detach().clone() / (1 + sigmas[0].to(x.dtype)) for _ in range(2)]
    vel = np.zeros((2, 2, num_steps) + tuple(action_shape), dtype=np.float32)   # [owner, model, step, 16, 7]
    for step in range(num_steps):
        sigma_value = sigmas[step].to(x.dtype)
        sigma_batch = sigma_value.expand(x.shape[0])
        owner_velocities = []
        for owner in range(2):
            x_sigma = x if step == 0 else trajectories[owner] * (1 + sigma_value)
            predictions = [d(x_sigma, sigma_batch) for d in denoisers]
            velocities = [dv.edm_x0_to_clean_velocity(x_sigma, p, sigma_batch) for p in predictions]
            for model in range(2):
                vel[owner, model, step] = dv.extract_action_chunk(velocities[model], action_latent_idx, action_shape)[0].float().cpu().numpy()
            owner_velocities.append(velocities[owner])
        if step < num_steps - 1:
            delta = (times[step + 1] - times[step]).to(x.dtype)
            trajectories = [t + delta * v for t, v in zip(trajectories, owner_velocities)]
    return {"vel": vel, "sigmas": sigmas.float().cpu().numpy(), "times": times.cpu().numpy()}

def record_one_path(x, sigma, denoiser, action_latent_idx, action_shape, num_steps, sigma_min):
    """Noise floor: the TEACHER alone along its own path. Records, per step, the extracted action velocity u and the extracted clean prediction x0
    (both [16, 7]), so two noise draws of the same model can be compared in the same units as the student-teacher VFD
    (at one state: u_T - u_S = (1 + 1/sigma) (x0_T - x0_S))."""
    from cosmos_policy._src.imaginaire.modules.res_sampler import get_rev_ts
    from cosmos_policy.uncertainty import dropout_vfd as dv

    sigma_max = float(sigma.float().mean().item())
    sigmas = get_rev_ts(sigma_min, sigma_max, num_steps - 1, ts_order=7).to(x.device)
    times = dv.edm_sigma_to_clean_time(sigmas).float()
    traj = x.detach().clone() / (1 + sigmas[0].to(x.dtype))
    vel = np.zeros((num_steps,) + tuple(action_shape), dtype=np.float32)
    x0s = np.zeros_like(vel)
    for step in range(num_steps):
        sigma_value = sigmas[step].to(x.dtype)
        sigma_batch = sigma_value.expand(x.shape[0])
        x_sigma = x if step == 0 else traj * (1 + sigma_value)
        pred = denoiser(x_sigma, sigma_batch)
        u = dv.edm_x0_to_clean_velocity(x_sigma, pred, sigma_batch)
        vel[step] = dv.extract_action_chunk(u, action_latent_idx, action_shape)[0].float().cpu().numpy()
        x0s[step] = dv.extract_action_chunk(pred, action_latent_idx, action_shape)[0].float().cpu().numpy()
        if step < num_steps - 1:
            traj = traj + (times[step + 1] - times[step]).to(x.dtype) * u
    return {"vel": vel, "x0": x0s, "sigmas": sigmas.float().cpu().numpy(), "times": times.cpu().numpy()}

def suite_prompt(row, suite=None):
    """The suite instruction of the anchor's task, exactly the string the stage rollouts used (--task-set <suite>_all)."""
    from star import tasks
    suite = suite or tasks.SUITE
    from cosmos_policy.config.experiment.libero_task_constants import (
        LIBERO_SUITE_TASK_ID_TO_DESCRIPTION,
    )
    expected = LIBERO_SUITE_TASK_ID_TO_DESCRIPTION[suite][int(row["task_id"])].replace("_", " ")
    if row.get("task_description", expected) != expected:
        raise ValueError(f"{row['sample_id']}: task_description {row['task_description']!r} is not the {suite} instruction {expected!r}")
    return expected

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--anchors", type=Path, required=True)
    ap.add_argument("--teacher", type=Path, required=True)
    ap.add_argument("--student", type=Path, required=True)
    ap.add_argument("--stats", type=Path, required=True)
    ap.add_argument("--t5", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--steps", type=int, default=5)
    ap.add_argument("--seed", type=int, default=195)
    ap.add_argument("--mode", choices=("pair", "floor"), default="pair",
                    help="pair: teacher+student (student-teacher VFD); floor: teacher alone under two noise draws (seeds seed+1000+n, seed+2000+n)")
    a = ap.parse_args()

    import cosmos_policy.experiments.robot.cosmos_utils as cu
    from cosmos_policy.experiments.robot.libero.run_libero_eval import PolicyEvalConfig
    from cosmos_policy.uncertainty import dropout_vfd as dv
    from cosmos_policy.utils.utils import set_seed_everywhere

    class RecordingProbe(dv.DeepEnsembleVFDProbe):
        def __call__(self, x, sigma, primary_denoiser):
            if self._summary is not None:
                return
            self._summary = record_two_path(x, sigma, [primary_denoiser, self._secondary_denoiser], self.action_latent_idx, self.action_shape,
                                            self.num_steps, self.sigma_min)

    class FloorProbe(dv.DeepEnsembleVFDProbe):
        def prepare(self, data_batch, guidance, **kwargs):
            pass

        def __call__(self, x, sigma, primary_denoiser):
            if self._summary is None:
                self._summary = record_one_path(x, sigma, primary_denoiser, self.action_latent_idx, self.action_shape, self.num_steps, self.sigma_min)

    class _Stub:   # the floor mode has no second model; get_action only requires that one is attached
        pass

    cu.DeepEnsembleVFDProbe = FloorProbe if a.mode == "floor" else RecordingProbe
    set_seed_everywhere(a.seed)
    cu.init_t5_text_embeddings_cache(str(a.t5))
    stats = cu.load_dataset_stats(str(a.stats))
    cfg = PolicyEvalConfig(config="cosmos_predict2_2b_480p_libero_base_stage_inference_only", ckpt_path=str(a.teacher), config_file="cosmos_policy/config/config.py",
                           use_third_person_image=True, use_wrist_image=True, use_proprio=True, normalize_proprio=True, unnormalize_actions=True, trained_with_image_aug=True,
                           use_jpeg_compression=True, chunk_size=16, num_open_loop_steps=16, deterministic=True, randomize_seed=False, use_variance_scale=False,
                           num_denoising_steps_action=a.steps, use_ensemble_vfd=True, vfd_ensemble_ckpt_path=str(a.student), vfd_final_steps=3)
    model, _ = cu.get_model(cfg)
    model._ensemble_vfd_model = _Stub() if a.mode == "floor" else cu.get_model(cfg, str(a.student))[0]
    torch.backends.cudnn.benchmark = False

    rows = [json.loads(l) for l in (a.anchors / "metadata.jsonl").read_text().splitlines()]
    proprio = {r["sample_id"]: np.asarray(r["proprio"], dtype=np.float32) for r in (json.loads(l) for l in (a.anchors / "proprio.jsonl").read_text().splitlines())}
    rows = sorted(rows, key=lambda r: r["sample_id"])
    if a.limit:
        rows = rows[:: max(1, len(rows) // a.limit)][: a.limit]
    mine = [r for i, r in enumerate(rows) if i % a.num_shards == a.shard]
    out = {"vel": [], "task": [], "phase": [], "sample_id": []}
    started = time.time()
    rec = None
    for n, r in enumerate(mine):
        observation = {"primary_image": np.asarray(Image.open(a.anchors / r["primary_image"]).convert("RGB")).copy(),
                       "wrist_image": np.asarray(Image.open(a.anchors / r["wrist_image"]).convert("RGB")).copy(), "proprio": proprio[r["sample_id"]]}
        prompt = suite_prompt(r)
        if a.mode == "floor":
            recs = [cu.get_action(cfg, model, stats, observation, prompt, seed=a.seed + 1000 * j + n, randomize_seed=False, num_denoising_steps_action=a.steps,
                                  generate_future_state_and_value_in_parallel=False)["vfd"] for j in (1, 2)]
            rec = recs[0]
            out["vel"].append(np.stack([x["vel"] for x in recs])); out.setdefault("x0", []).append(np.stack([x["x0"] for x in recs]))
        else:
            result = cu.get_action(cfg, model, stats, observation, prompt, seed=a.seed + n, randomize_seed=False, num_denoising_steps_action=a.steps,
                                   generate_future_state_and_value_in_parallel=False)
            rec = result["vfd"]
            out["vel"].append(rec["vel"])
        out["task"].append(r["task_id"]); out["phase"].append(r["phase_id"]); out["sample_id"].append(r["sample_id"])
        if n % 20 == 0:
            print(f"[vfd] shard {a.shard}: {n + 1}/{len(mine)} ({(n + 1) / (time.time() - started):.2f} anchors/s)", flush=True)
    if rec is None:
        raise SystemExit(f"shard {a.shard}: no anchors")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    extra = {"x0": np.stack(out["x0"])} if a.mode == "floor" else {}
    np.savez_compressed(a.out, vel=np.stack(out["vel"]), task=np.asarray(out["task"]), phase=np.asarray(out["phase"]), sample_id=np.asarray(out["sample_id"]),
                        sigmas=rec["sigmas"], times=rec["times"], steps=a.steps, **extra)
    print(f"[vfd] shard {a.shard} complete: {len(mine)} anchors -> {a.out}", flush=True)

if __name__ == "__main__":
    main()
