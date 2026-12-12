"""GPU check that ShardedMasterWeights performs the MasterWeights update, including save / resume.

  torchrun --nproc-per-node 4 -m star.train.verify_sharded_master --output verdict.json
"""

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist

from star.train.common import MasterWeights, load_master_checkpoint
from star.train.sharded_master import ShardedMasterWeights

SHAPES = [(4096, 4096)] * 6 + [(11008, 4096), (4096, 11008), (1001,), (4097, 3), (37, 41, 43), (50_000_000,), (7,)]

STEPS, LR, CLIP = 8, 1e-4, 1.0

def make_net(seed):
    generator = torch.Generator().manual_seed(seed)
    params = [torch.nn.Parameter((torch.randn(shape, generator=generator) * 0.02).to(torch.bfloat16).cuda()) for shape in SHAPES]
    net = torch.nn.ParameterList(params)
    return SimpleNamespace(net=net)

def fake_backward(model, step, rank):
    generator = torch.Generator(device="cuda").manual_seed(1000 * step + rank)
    loss = sum((p.float() * torch.randn(p.shape, generator=generator, device="cuda") * (0.5 + rank)).sum() for p in model.net)
    loss.backward()

def run(model, master, rank):
    norms = []
    for step in range(1, STEPS + 1):
        master.zero_grad()
        fake_backward(model, step, rank)
        master.all_reduce_mean()
        norms.append(master.step(LR * min(1., step / 3), CLIP))
    return norms

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    dist.init_process_group("nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    a, b = make_net(0), make_net(0)
    replicated, sharded = MasterWeights(a, LR), ShardedMasterWeights(b, LR)
    norms_a, norms_b = run(a, replicated, rank), run(b, sharded, rank)
    payload = sharded.full_state(STEPS)
    verdict = {}
    if rank == 0:
        diff = lambda xs, ys: max(float((x.float().cpu() - y.float().cpu()).abs().max()) for x, y in zip(xs, ys))
        rel = lambda xs, ys: max(float(((x.float().cpu() - y.float().cpu()).abs() / (y.float().cpu().abs() + 1e-12)).max()) for x, y in zip(xs, ys))
        state = replicated.optimizer.state
        bf16_equal = sum(int(torch.equal(p.cpu(), q.cpu())) for p, q in zip(a.net, b.net))
        bf16_mismatch = sum(int((p.cpu() != q.cpu()).sum()) for p, q in zip(a.net, b.net))
        verdict = {"world": world, "parameters": sum(p.numel() for p in a.net), "steps": STEPS,
                   "grad_norm_replicated": norms_a, "grad_norm_sharded": norms_b,
                   "grad_norm_max_rel_diff": max(abs(x - y) / x for x, y in zip(norms_a, norms_b)),
                   "masters_max_abs_diff": diff(payload["masters"], replicated.masters),
                   "exp_avg_max_abs_diff": diff([payload["optimizer"]["state"][i]["exp_avg"] for i in range(len(SHAPES))],
                                                [state[m]["exp_avg"] for m in replicated.masters]),
                   "exp_avg_sq_max_rel_diff": rel([payload["optimizer"]["state"][i]["exp_avg_sq"] for i in range(len(SHAPES))],
                                                  [state[m]["exp_avg_sq"] for m in replicated.masters]),
                   "bf16_tensors_identical": f"{bf16_equal}/{len(SHAPES)}", "bf16_elements_different": bf16_mismatch,
                   "bf16_elements_total": sum(p.numel() for p in a.net)}
        path = args.output.with_suffix(".ckpt.pt")
        torch.save(payload, path)
    dist.barrier()
    path = args.output.with_suffix(".ckpt.pt")
    c, d = make_net(1), make_net(2)
    fresh_sharded, fresh_replicated = ShardedMasterWeights(c, LR), MasterWeights(d, LR)
    step_c, step_d = fresh_sharded.load_checkpoint(path), load_master_checkpoint(fresh_replicated, path)
    reloaded = fresh_sharded.full_state(step_c)
    if rank == 0:
        verdict["checkpoint_roundtrip"] = {
            "steps": [step_c, step_d],
            "sharded_reload_masters_identical": all(torch.equal(x, y) for x, y in zip(reloaded["masters"], payload["masters"])),
            "sharded_reload_moments_identical": all(torch.equal(reloaded["optimizer"]["state"][i][k], payload["optimizer"]["state"][i][k])
                                                    for i in range(len(SHAPES)) for k in ("exp_avg", "exp_avg_sq")),
            "replicated_loads_sharded_file": all(torch.equal(m.cpu(), x) for m, x in zip(fresh_replicated.masters, payload["masters"])),
            "bf16_weights_after_load_identical": all(torch.equal(p.cpu(), q.cpu()) for p, q in zip(c.net, d.net))}
        ok = (verdict["grad_norm_max_rel_diff"] < 1e-5 and verdict["masters_max_abs_diff"] < 1e-6 and verdict["exp_avg_max_abs_diff"] < 1e-6
              and verdict["exp_avg_sq_max_rel_diff"] < 1e-4 and verdict["bf16_elements_different"] <= 1e-5 * verdict["bf16_elements_total"]
              and all(v for k, v in verdict["checkpoint_roundtrip"].items() if k != "steps"))
        verdict["passed"] = bool(ok)
        args.output.write_text(json.dumps(verdict, indent=1) + "\n")
        print(json.dumps(verdict, indent=1), flush=True)
        path.unlink()
    dist.barrier()
    dist.destroy_process_group()
    if rank == 0 and not verdict["passed"]:
        raise SystemExit("ShardedMasterWeights does not match MasterWeights within tolerance")

if __name__ == "__main__":
    main()
