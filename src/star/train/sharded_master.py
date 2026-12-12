"""fp32 master weights and AdamW state sharded across data-parallel ranks (ZeRO-1): each rank updates its slice, then the
bf16 weights are all-gathered. Same update as train.common.MasterWeights (checked by star.train.verify_sharded_master).
"""

import bisect
import math

import torch
import torch.distributed as dist

CHUNK = 32 * 1024 * 1024   # elements per collective chunk (bounds the transient buffers)

class ShardedMasterWeights:
    def __init__(self, model, lr):
        self.world, self.rank = dist.get_world_size(), dist.get_rank()
        self.params = [p for p in model.net.parameters() if p.requires_grad]
        self.numels = [p.numel() for p in self.params]
        self.offsets = [0]
        for n in self.numels:
            self.offsets.append(self.offsets[-1] + n)
        self.total = self.offsets[-1]
        self.shard = math.ceil(self.total / self.world)
        device = self.params[0].device
        self.flat_grad = torch.zeros(self.shard * self.world, dtype=torch.float32, device=device)
        for param, start, n in zip(self.params, self.offsets, self.numels):
            param.register_post_accumulate_grad_hook(self._fold(self.flat_grad[start:start + n].view_as(param)))
        self.lo = self.rank * self.shard
        self.master = torch.zeros(self.shard, dtype=torch.float32, device=device)
        with torch.no_grad():
            for index, start, stop in self._overlaps(self.lo, self.lo + self.shard):
                p0 = self.offsets[index]
                self.master[start - self.lo:stop - self.lo] = self.params[index].detach().reshape(-1)[start - p0:stop - p0].float()
        self.master.grad = torch.zeros_like(self.master)
        self.optimizer = torch.optim.AdamW([self.master], lr=lr, weight_decay=0, foreach=True)
        self.optimizer.state[self.master] = {"step": torch.tensor(0.), "exp_avg": torch.zeros_like(self.master),
                                             "exp_avg_sq": torch.zeros_like(self.master)}

    @staticmethod
    def _fold(view):
        def hook(param):
            view.add_(param.grad)
            param.grad = None
        return hook

    def _overlaps(self, lo, hi):
        """(param index, global start, global stop) for every parameter overlapping the global flat range [lo, hi)."""
        hi = min(hi, self.total)
        index = max(bisect.bisect_right(self.offsets, lo) - 1, 0)
        while lo < hi and index < len(self.params):
            stop = min(hi, self.offsets[index + 1])
            if stop > lo:
                yield index, lo, stop
            lo = stop
            index += 1

    def _write_params(self, global_start, values):
        """Copy a contiguous run of the global flat order into the bf16 params."""
        for index, start, stop in self._overlaps(global_start, global_start + values.numel()):
            p0 = self.offsets[index]
            self.params[index].view(-1)[start - p0:stop - p0].copy_(values[start - global_start:stop - global_start])

    def zero_grad(self):
        self.flat_grad.zero_()

    def all_reduce_mean(self):
        dist.reduce_scatter_tensor(self.master.grad, self.flat_grad, op=dist.ReduceOp.SUM)
        self.master.grad /= self.world

    def step(self, lr, clip=1.):
        square = self.master.grad.float().pow(2).sum()
        dist.all_reduce(square)
        norm = float(square.sqrt())
        if not math.isfinite(norm):
            raise RuntimeError(f"The total norm of order 2.0 for gradients is non-finite: {norm}")
        self.master.grad.mul_(min(clip / (norm + 1e-6), 1.0))
        for group in self.optimizer.param_groups:
            group["lr"] = lr
        self.optimizer.step()
        with torch.no_grad():
            local = self.master.to(self.params[0].dtype)
            for c in range(0, self.shard, CHUNK):
                piece = local[c:c + CHUNK].contiguous()
                gathered = torch.empty(piece.numel() * self.world, dtype=piece.dtype, device=piece.device)
                dist.all_gather_into_tensor(gathered, piece)
                for r in range(self.world):
                    start = r * self.shard + c
                    if start < self.total:
                        self._write_params(start, gathered[r * piece.numel():(r + 1) * piece.numel()][:max(0, self.total - start)])
            del local
        return norm

    def checksum(self):
        with torch.no_grad():
            return float(sum(p.float().sum() for p in self.params[::7]))

    def _gather_flat(self, tensor):
        """Full flat fp32 copy of a sharded tensor on rank 0 (CPU), None elsewhere; chunked collectives."""
        out = torch.empty(self.shard * self.world, dtype=torch.float32) if self.rank == 0 else None
        for c in range(0, self.shard, CHUNK):
            piece = tensor[c:c + CHUNK].contiguous()
            gathered = torch.empty(piece.numel() * self.world, dtype=piece.dtype, device=piece.device)
            dist.all_gather_into_tensor(gathered, piece)
            if self.rank == 0:
                cpu = gathered.cpu()
                for r in range(self.world):
                    out[r * self.shard + c:r * self.shard + c + piece.numel()] = cpu[r * piece.numel():(r + 1) * piece.numel()]
            del gathered
        return out[:self.total] if out is not None else None

    def full_state(self, step):
        """Collective (every rank calls it). On rank 0: the MasterWeights checkpoint payload {masters, optimizer, step}; elsewhere None."""
        state = self.optimizer.state[self.master]
        flats = {name: self._gather_flat(t) for name, t in (("masters", self.master), ("exp_avg", state["exp_avg"]),
                                                            ("exp_avg_sq", state["exp_avg_sq"]))}
        if self.rank != 0:
            return None
        split = lambda flat: [flat[a:b].view(p.shape).clone() for p, a, b in zip(self.params, self.offsets, self.offsets[1:])]
        masters, exp_avg, exp_avg_sq = split(flats["masters"]), split(flats["exp_avg"]), split(flats["exp_avg_sq"])
        group = {k: v for k, v in self.optimizer.state_dict()["param_groups"][0].items() if k != "params"}
        optimizer = {"state": {i: {"step": state["step"].clone(), "exp_avg": exp_avg[i], "exp_avg_sq": exp_avg_sq[i]} for i in range(len(self.params))},
                     "param_groups": [dict(group, params=list(range(len(self.params))))]}
        return {"masters": masters, "optimizer": optimizer, "step": step}

    def load_checkpoint(self, path):
        """Every rank: read a MasterWeights-format checkpoint, keep this rank's slice of masters and moments, copy the masters into the
        bf16 params. Returns the saved step."""
        with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
            payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        saved = payload["masters"]
        if len(saved) != len(self.params) or any(a.shape != b.shape for a, b in zip(saved, self.params)):
            raise ValueError("Master checkpoint does not match the model's trainable parameters")
        moments = payload["optimizer"]["state"]
        state = self.optimizer.state[self.master]
        with torch.no_grad():
            for index, start, stop in self._overlaps(self.lo, self.lo + self.shard):
                p0, a, b = self.offsets[index], start - self.lo, stop - self.lo
                self.master[a:b] = saved[index].reshape(-1)[start - p0:stop - p0].to(self.master.device, torch.float32)
                state["exp_avg"][a:b] = moments[index]["exp_avg"].reshape(-1)[start - p0:stop - p0].to(self.master.device)
                state["exp_avg_sq"][a:b] = moments[index]["exp_avg_sq"].reshape(-1)[start - p0:stop - p0].to(self.master.device)
            state["step"] = moments[0]["step"].clone().float()
            for param, value in zip(self.params, saved):
                param.copy_(value.to(device=param.device, dtype=torch.float32))
        return int(payload["step"])
