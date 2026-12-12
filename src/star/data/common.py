"""Shared data helpers: the dev-episode rule, native min/max statistics, and raw JPEG frame bytes. CPU only."""


import hashlib
from pathlib import Path

import numpy as np

STAT_KEYS = ("actions_min", "actions_max", "proprio_min", "proprio_max")

def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(16 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def demo_number(name):
    if not name.startswith("demo_") or not name.removeprefix("demo_").isdigit():
        raise ValueError(f"Unexpected demo key {name}")
    return int(name.removeprefix("demo_"))

def choose_split(demo_names):
    """{demo: 'dev'|'train'} with exactly one dev demo: the lowest number % 10 == 5 present."""
    names = sorted(demo_names, key=demo_number)
    if len(set(names)) != len(names):
        raise ValueError("Duplicate demo keys")
    candidates = [name for name in names if demo_number(name) % 10 == 5]
    if not candidates:
        raise ValueError("No demo with number % 10 == 5")
    return {name: "dev" if name == candidates[0] else "train" for name in names}

def fit_statistics(episodes):
    """Native statistics over [{'actions': (T,7), 'proprio': (T,9)}], arrays cast to float32 as the native loader does."""
    from cosmos_policy.datasets.dataset_utils import calculate_dataset_statistics

    data = {i: {"actions": np.asarray(e["actions"], dtype=np.float32), "proprio": np.asarray(e["proprio"], dtype=np.float32)}
            for i, e in enumerate(episodes)}
    return {key: np.asarray(value).tolist() for key, value in calculate_dataset_statistics(data).items()}

def post_normalization_statistics(episodes, statistics):
    from cosmos_policy.datasets.dataset_utils import (
        calculate_dataset_statistics,
        rescale_data,
    )

    data = {i: {"actions": np.asarray(e["actions"], dtype=np.float32), "proprio": np.asarray(e["proprio"], dtype=np.float32)}
            for i, e in enumerate(episodes)}
    stats = {k: np.asarray(v) for k, v in statistics.items()}
    data = rescale_data(rescale_data(data, stats, "actions"), stats, "proprio")
    return {key: np.asarray(value).tolist() for key, value in calculate_dataset_statistics(data).items()}

def frame_bytes(dataset, frame):
    value = dataset[frame]
    return value if isinstance(value, bytes) else value.tobytes()
