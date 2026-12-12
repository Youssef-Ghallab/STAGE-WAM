"""Data side of the continual stage trainer (star.train.continual). CPU-only, importable without a GPU.

Microbatch kinds of one optimizer step (every microbatch is homogeneous):
  current task, real demonstrations      anchor | policy | world        (as in the base stage)
  old tasks, no stored old-task data     distill | rpolicy | rworld
    distill  teacher-generated anchor latent, noised to a training sigma; the student's anchor slots are trained to match
             the frozen teacher's clean prediction at that sigma (AnchorStore)
    rpolicy  teacher-rollout transition at a chunk boundary, policy role: the action slot is the target
    rworld   the same transitions, world-model role: given the recorded action chunk, the complete future state
rpolicy / rworld read the sparse replay export (star.replay.export: 16K+1 storage rows, observations only at chunk boundaries)
with the same packing, normalization and augmentation as the native LIBERODataset, but decode lazily: only K+1 boundary JPEGs per rollout are kept in memory.
"""

import hashlib
import json
import pickle
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

from star.data.proprio import clip_normalized_proprio_enabled

KINDS = ("anchor", "policy", "world", "distill", "rpolicy", "rworld")

CURRENT_KINDS = ("anchor", "policy", "world")

NATIVE_KINDS = ("policy", "world")          # served by the native LIBERODataset (current task)

REPLAY_ROLE_KINDS = ("rpolicy", "rworld")   # served by ReplayDataset

SAMPLE_MODE = {"policy": "policy", "world": "world", "rpolicy": "policy", "rworld": "world"}

CHUNK = 16

IMAGE_SIZE = 224

STAT_KEYS = ("proprio_min", "proprio_max", "actions_min", "actions_max")

DEFAULT_MIX = "anchor=5,policy=5,world=5,distill=5,rpolicy=5,rworld=5"

def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()

def parse_mix(text):
    """'anchor=5,policy=5,...' -> {kind: share} for every kind (missing kinds 0); integer shares, at least one positive."""
    mix = dict.fromkeys(KINDS, 0)
    for item in filter(None, text.split(",")):
        kind, _, share = item.partition("=")
        if kind not in mix or not share.strip().lstrip("-").isdigit() or int(share) < 0:
            raise ValueError(f"Invalid --mix entry {item!r}; kinds are {KINDS}, shares non-negative integers")
        mix[kind] = int(share)
    if not any(mix.values()):
        raise ValueError("--mix needs a positive share")
    return mix

def counts_per_rank(mix, accumulation):
    """Exact integer microbatch counts per kind on every rank."""
    total = sum(mix.values())
    if accumulation % total:
        raise ValueError(f"{accumulation} microbatches per rank cannot be split exactly by mix {mix} (sum {total})")
    return {kind: accumulation * share // total for kind, share in mix.items()}

def continual_schedule(mix, accumulation):
    """Interleaved list of kinds for one rank's microbatches (round-robin over KINDS, exact counts)."""
    remaining = counts_per_rank(mix, accumulation)
    schedule = []
    while len(schedule) < accumulation:
        for kind in KINDS:
            if remaining[kind]:
                schedule.append(kind)
                remaining[kind] -= 1
    return schedule

def batch_shares(schedule, microbatch, world):
    """Examples per kind in one global batch, and the current-task / replay split."""
    examples = {kind: schedule.count(kind) * microbatch * world for kind in KINDS}
    total = sum(examples.values())
    current = sum(examples[k] for k in CURRENT_KINDS)
    return {"examples": examples, "total": total, "current": current, "replay": total - current,
            "current_fraction": current / total}

class ScheduledBatches(torch.utils.data.Sampler):
    """Per-step, per-rank, per-microbatch index draws, stateless and resumable (same idea as joint_train.TransitionBatches).

    Yields draw(step, position) for every microbatch of `schedule` whose kind is in `kinds`, in schedule order.
    """

    def __init__(self, draw, schedule, kinds, start_step, steps):
        self.draw, self.schedule, self.kinds = draw, list(schedule), tuple(kinds)
        self.start_step, self.steps = start_step, steps

    def __iter__(self):
        for step in range(self.start_step + 1, self.steps + 1):
            for position, kind in enumerate(self.schedule):
                if kind in self.kinds:
                    yield self.draw(step, position)

    def __len__(self):
        return (self.steps - self.start_step) * sum(kind in self.kinds for kind in self.schedule)

def native_draw(size, microbatch, seed, rank):
    """Uniform draws over a native dataset's steps (the formula of joint_train.TransitionBatches.indices)."""
    def draw(step, position):
        generator = torch.Generator().manual_seed(seed * 1_000_003 + step * 10_007 + rank * 101 + position)
        return torch.randint(0, size, (microbatch,), generator=generator).tolist()
    return draw


def replay_draw(task_ranges, microbatch, seed, rank):
    """Old tasks uniformly, then a uniform (rollout, chunk boundary) inside the task. task_ranges: [(start, count)]."""
    def draw(step, position):
        generator = torch.Generator().manual_seed(seed * 1_000_003 + 555_555 + step * 10_007 + rank * 101 + position)
        tasks = torch.randint(0, len(task_ranges), (microbatch,), generator=generator).tolist()
        fractions = torch.rand(microbatch, generator=generator).tolist()
        return [task_ranges[t][0] + min(int(f * task_ranges[t][1]), task_ranges[t][1] - 1) for t, f in zip(tasks, fractions)]
    return draw

def focus_replay_draw(task_ranges, focus, share, microbatch, seed, rank):
    """replay_draw with a `share` of the draws taken from `focus`, a probability vector over replay items (focus second stage, 2026-10-17).

    The other draws are exactly replay_draw's (same generator, same items), so a focus run and its uniform control differ only in the
    draws that the coin assigns to the focus distribution. A separate generator decides the coin and the focus pick."""
    base = replay_draw(task_ranges, microbatch, seed, rank)
    cdf = torch.cumsum(torch.as_tensor(focus, dtype=torch.float64), 0)
    if cdf.numel() != sum(count for _, count in task_ranges) or not torch.isfinite(cdf).all() or cdf[-1] <= 0:
        raise ValueError("focus must be a non-negative vector with one entry per replay item")
    cdf = cdf / cdf[-1]
    if not 0.0 <= share <= 1.0:
        raise ValueError(f"focus share {share} outside [0, 1]")

    def draw(step, position):
        items = base(step, position)
        generator = torch.Generator().manual_seed(seed * 1_000_003 + 777_777 + step * 10_007 + rank * 101 + position)
        coins = torch.rand(microbatch, generator=generator, dtype=torch.float64).tolist()
        picks = torch.searchsorted(cdf, torch.rand(microbatch, generator=generator, dtype=torch.float64), right=True)
        picks = picks.clamp_max(cdf.numel() - 1).tolist()
        return [pick if coin < share else item for item, coin, pick in zip(items, coins, picks)]
    return draw

def load_focus(path, replay):
    """focus.json (focus_scores.py) -> probability vector aligned with `replay`; every item key must match replay.describe(i)."""
    payload = json.loads(Path(path).read_text())
    items, probs = payload["items"], payload["focus_probability"]
    if len(items) != len(replay) or len(probs) != len(replay):
        raise ValueError(f"{path}: {len(items)} items for a replay of {len(replay)}")
    for i, item in enumerate(items):
        if item != replay.describe(i):
            raise ValueError(f"{path}: item {i} is {item}, replay has {replay.describe(i)}")
    if payload.get("replay_manifest_sha256") != sha256_file(Path(replay.export_dir) / "manifest.json"):
        raise ValueError(f"{path}: scored a different replay export")
    return np.asarray(probs, dtype=np.float64), payload

def normalize_minmax(values, low, high, proprio=False):
    """Native rescale_data formula, float64 as in the native loader (float32 array x float64 statistics).

    proprio=True applies the clip normalization policy when the launcher enabled it (data.clip_normalized_proprio_enabled),
    exactly as the patched native loader does for its proprio keys; actions are never clipped."""
    normalized = 2 * ((values - low) / (high - low)) - 1
    if proprio and clip_normalized_proprio_enabled():
        normalized = np.clip(normalized, -1.0, 1.0)
    return normalized

def load_statistics(path):
    stats = {key: np.asarray(value) for key, value in json.loads(Path(path).read_text()).items()}
    missing = [key for key in STAT_KEYS if key not in stats]
    if missing:
        raise ValueError(f"{path} lacks {missing}")
    return stats

def check_same_minmax(first, second, context):
    """Replay files carry their own dataset_statistics.json; min/max must equal the run's frozen normalization."""
    for key in STAT_KEYS:
        if not np.array_equal(np.asarray(first[key], dtype=np.float64), np.asarray(second[key], dtype=np.float64)):
            raise AssertionError(f"{context}: {key} differs from the frozen normalization")

class ReplayDataset(torch.utils.data.Dataset):
    """Teacher-rollout transitions at chunk boundaries from a replay export directory (star.replay.export).

    export_dir/{READY, manifest.json, replay/<task>_demo.hdf5, replay/dataset_statistics.json}. One item = one complete
    16-action transition: current frame at row 16k, action chunk rows 16k..16k+15, future frame at row 16(k+1), for
    k in 0..K-1 of every rollout. Rows between boundaries are repeated storage rows, never observations, and are
    unreachable by construction. Items are grouped by task (task_ranges) so samplers can balance tasks.
    """

    def __init__(self, export_dir, task_ids, statistics, t5_path, use_image_aug=True, image_size=IMAGE_SIZE,
                 check_ready=True):
        import h5py
        from cosmos_policy.config.experiment.libero_task_constants import (
            get_replay_tasks,
        )
        from cosmos_policy.datasets.dataset_utils import instruction_from_hdf5_filename

        self.export_dir = Path(export_dir)
        manifest_path = self.export_dir / "manifest.json"
        if check_ready and (self.export_dir / "READY").read_text().strip() != sha256_file(manifest_path):
            raise ValueError(f"{self.export_dir}: READY does not certify manifest.json")
        self.manifest = json.loads(manifest_path.read_text())
        self.chunks = int(self.manifest["keep_chunks"])
        self.task_ids = list(task_ids)
        self.stats = {key: np.asarray(statistics[key], dtype=np.float64) for key in STAT_KEYS}
        replay_stats = self.export_dir / "replay" / "dataset_statistics.json"
        if replay_stats.is_file():
            check_same_minmax(self.stats, load_statistics(replay_stats), str(replay_stats))
        self.use_image_aug, self.image_size = use_image_aug, image_size
        with open(t5_path, "rb") as stream:
            self.t5 = pickle.load(stream)
        from star import tasks as long_tasks
        instructions = get_replay_tasks(long_tasks.SUITE, self.task_ids)
        by_task = {int(entry["task_id"]): entry for entry in self.manifest["files"]}
        boundaries = np.arange(0, CHUNK * self.chunks + 1, CHUNK)
        rows = CHUNK * self.chunks + 1
        self.demos, self.index, self.task_ranges = [], [], []
        self.excluded = {}
        for task, instruction in zip(self.task_ids, instructions):
            if task not in by_task:
                raise ValueError(f"{self.export_dir}: no replay file for task {task}")
            entry = by_task[task]
            path = self.export_dir / "replay" / Path(entry["path"]).name
            if instruction_from_hdf5_filename(str(path)) != instruction:
                raise AssertionError(f"{path}: file name does not give instruction {instruction!r}")
            start = len(self.index)
            with h5py.File(path, "r") as handle:
                if not bool(handle.attrs["synthetic_teacher_rollout"]) or bool(handle.attrs["value_targets_valid"]) \
                        or int(handle.attrs["chunks"]) != self.chunks:
                    raise ValueError(f"{path}: not a sparse outcome-unlabelled teacher replay file with {self.chunks} chunks")
                names = sorted(handle["data"], key=lambda n: int(n.split("_")[1]))
                for name in names:
                    group = handle[f"data/{name}"]
                    if {"success", "rewards", "dones", "values", "teacher_value_targets"} & set(group):
                        raise ValueError(f"{path}:{name}: outcome or value labels present")
                    expected = {"valid_chunk_start_indices": boundaries[:-1], "observation_action_indices": boundaries,
                                "observation_valid_mask": np.isin(np.arange(rows), boundaries),
                                "action_valid_mask": np.arange(rows) < rows - 1}
                    for key, value in expected.items():
                        if key not in group or not np.array_equal(group[key][:], value):
                            raise ValueError(f"{path}:{name}: invalid sparse layout field {key}")
                    actions = group["actions"][:].astype(np.float32)
                    proprio = group["robot_states"][:].astype(np.float32)
                    if actions.shape != (rows, 7) or proprio.shape != (rows, 9):
                        raise ValueError(f"{path}:{name}: unexpected array shapes {actions.shape} {proprio.shape}")
                    frames = {}
                    for view, key in (("primary", "agentview_rgb_jpeg"), ("wrist", "eye_in_hand_rgb_jpeg")):
                        frames[view] = [np.frombuffer(group[f"obs/{key}"][int(row)].tobytes(), dtype=np.uint8)
                                        for row in boundaries]
                    self.demos.append({
                        "task": task, "command": instruction, "name": name, "file": path.name,
                        "actions": normalize_minmax(actions.astype(np.float64), self.stats["actions_min"], self.stats["actions_max"]),
                        "proprio": normalize_minmax(proprio.astype(np.float64), self.stats["proprio_min"], self.stats["proprio_max"], proprio=True),
                        "primary": frames["primary"], "wrist": frames["wrist"]})
                    self.index += [(len(self.demos) - 1, k) for k in range(self.chunks)]
            self.task_ranges.append((start, len(self.index) - start))
            if len(self.index) == start:
                raise ValueError(f"{path}: no rollouts")
            if instruction not in self.t5:
                raise KeyError(f"No T5 embedding for {instruction!r} in {t5_path}")

    def __len__(self):
        return len(self.index)

    def counts_per_task(self):
        return {task: count for task, (_, count) in zip(self.task_ids, self.task_ranges)}

    def describe(self, i):
        demo, k = self.index[i]
        return {"task": self.demos[demo]["task"], "rollout": self.demos[demo]["name"], "chunk": k}

    def _decode(self, payload):
        from cosmos_policy.datasets.dataset_utils import decode_jpeg_bytes_dataset

        return decode_jpeg_bytes_dataset([payload], image_size=self.image_size)[0]

    def __getitem__(self, i):
        from cosmos_policy.datasets.dataset_utils import preprocess_image
        from cosmos_policy.utils.utils import duplicate_array

        demo_index, k = self.index[i]
        demo = self.demos[demo_index]
        current, future = CHUNK * k, CHUNK * (k + 1)
        primary_now, wrist_now = self._decode(demo["primary"][k]), self._decode(demo["wrist"][k])
        primary_next, wrist_next = self._decode(demo["primary"][k + 1]), self._decode(demo["wrist"][k + 1])
        blank = np.zeros_like(primary_now)
        copies = 4
        image_list = [np.expand_dims(blank, axis=0),                       # 0 blank first frame (tokenizer), not duplicated
                      duplicate_array(blank, copies),                      # 1 current proprio slot
                      duplicate_array(wrist_now, copies),                  # 2 current wrist
                      duplicate_array(primary_now, copies),                # 3 current agent view
                      duplicate_array(blank, copies),                      # 4 action slot
                      duplicate_array(blank, copies),                      # 5 future proprio slot
                      duplicate_array(wrist_next, copies),                 # 6 future wrist
                      duplicate_array(primary_next, copies),               # 7 future agent view
                      duplicate_array(blank, copies)]                      # 8 value slot (never supervised)
        video = preprocess_image(np.concatenate(image_list, axis=0), final_image_size=self.image_size,
                                 normalize_images=False, use_image_aug=self.use_image_aug,
                                 stronger_image_aug=self.use_image_aug)
        return {
            "video": video, "actions": demo["actions"][current:current + CHUNK],
            "t5_text_embeddings": torch.squeeze(self.t5[demo["command"]]),
            "proprio": demo["proprio"][current], "future_proprio": demo["proprio"][future],
            "value_function_return": 0.0, "__key__": i, "synthetic_replay_mask": 1,
            "action_latent_idx": 4, "value_latent_idx": 8, "current_proprio_latent_idx": 1,
            "current_wrist_image_latent_idx": 2, "current_image_latent_idx": 3, "future_proprio_latent_idx": 5,
            "future_wrist_image_latent_idx": 6, "future_image_latent_idx": 7, "replay_task_id": demo["task"],
        }

class SlotLatents:
    """[N, 16, 3, 28, 28] latents of slots 5-7 -> full [B, 16, 9, 28, 28] clean-latent batches (other slots zero: the anchor
    path replaces them by constants anyway). Same indexing interface as full_train.ShardedLatents."""

    def __init__(self, slots, first_slot=5):
        if slots.ndim != 5 or slots.shape[2] != 3:
            raise ValueError(f"Expected [N,16,3,H,W] latents of the three anchor slots, got {tuple(slots.shape)}")
        self.slots, self.first = slots, first_slot

    def __len__(self):
        return len(self.slots)

    def __getitem__(self, indices):
        chosen = self.slots[list(indices)]
        full = torch.zeros(chosen.shape[0], chosen.shape[1], 9, *chosen.shape[3:], dtype=chosen.dtype)
        full[:, :, self.first:self.first + 3] = chosen
        return full

def load_anchor_store(path, expect_tasks=None, expect_per_cell=None):
    """teacher_anchors.pt written by teacher_anchors.py merge: rows + slot latents + normalized proprio."""
    payload = torch.load(path, map_location="cpu", weights_only=False)
    rows, slots, proprio = payload["rows"], payload["slots"], payload["proprio_normalized"]
    if not (len(rows) == len(slots) == len(proprio)) or tuple(proprio.shape[1:]) != (9,):
        raise ValueError(f"{path}: rows, latents and proprio disagree")
    if not torch.isfinite(slots.float()).all() or not torch.isfinite(proprio).all():
        raise ValueError(f"{path}: nonfinite anchor latents or proprio")
    cells = {}
    for row in rows:
        cells[(row["task_id"], row["phase_id"])] = cells.get((row["task_id"], row["phase_id"]), 0) + 1
    if expect_tasks is not None and {t for t, _ in cells} != set(expect_tasks):
        raise ValueError(f"{path}: anchors cover tasks {sorted({t for t, _ in cells})}, expected {sorted(expect_tasks)}")
    from star import tasks as long_tasks
    if expect_tasks is not None and set(cells) != long_tasks.cells(expect_tasks):
        raise ValueError(f"{path}: not every task/phase cell has anchors ({long_tasks.SUITE})")
    if expect_per_cell is not None and set(cells.values()) != {expect_per_cell}:
        raise ValueError(f"{path}: cells hold {sorted(set(cells.values()))} anchors, expected {expect_per_cell}")
    return rows, SlotLatents(slots), proprio.float(), payload.get("meta", {})

def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]

@contextmanager
def swapped_net(model, net):
    """Run model.denoise / model.sampler with another (frozen) net, then restore the student's net object."""
    original = model.net
    model.net = net
    try:
        yield
    finally:
        model.net = original
