"""Synchronized 9-D proprioception from LIBERO demos and the base-policy min/max normalization."""


import os

import numpy as np

STATE_ORDER = ["left_gripper_qpos", "right_gripper_qpos", "eef_x", "eef_y", "eef_z",
               "quat_x", "quat_y", "quat_z", "quat_w"]

def synchronized_proprio(demo, frame):
    """Correct the known frame-zero pre-settle robot_states mismatch using obs."""
    rotation = np.asarray(demo["obs/ee_ori"][frame], dtype=np.float64)
    angle = np.linalg.norm(rotation)
    quaternion = np.r_[rotation * (0.5 * np.sinc(angle / (2 * np.pi))), np.cos(angle / 2)]
    measured = np.r_[demo["obs/gripper_states"][frame], demo["obs/ee_pos"][frame], quaternion]
    raw = np.asarray(demo["robot_states"][frame], dtype=np.float64)
    if measured.shape != (9,) or raw.shape != (9,) or not np.isfinite(measured).all() or not np.isfinite(raw).all():
        raise ValueError("Expected finite 9D synchronized source state")
    if raw[5:] @ measured[5:] < 0:
        measured[5:] *= -1
    discrepancy = float(np.max(np.abs(raw - measured)))
    if frame != 0 and discrepancy > 1e-4:
        raise ValueError(f"Unsynchronized proprioception at {demo.name}/{frame}: {discrepancy}")
    state = measured if frame == 0 else raw.copy()
    norm = np.linalg.norm(state[5:])
    if norm < 1e-8:
        raise ValueError("Zero source quaternion")
    state[5:] /= norm
    return state, discrepancy

CLIP_ENV = "COSMOS_POLICY_CLIP_NORMALIZED_PROPRIO"

def clip_normalized_proprio_enabled():
    """Normalization policy 'clip' (review 2026-10-08, defect 4): set by the launcher as CLIP_ENV=1; read at call time so that the
    policy of the running job, not of the importing process, decides. The same switch gates the patched upstream rescalers."""
    return os.environ.get(CLIP_ENV) == "1"

def normalize_proprio(state, statistics):
    """Exact base-policy min/max transform; preserves extrapolation unless the clip policy is on (see clip_normalized_proprio_enabled)."""
    low, high = np.asarray(statistics["proprio_min"]), np.asarray(statistics["proprio_max"])
    if low.shape != (9,) or high.shape != (9,) or not np.isfinite(low).all() or not np.isfinite(high).all() or np.any(high <= low):
        raise ValueError("Invalid base-policy proprio min/max statistics")
    normalized = 2 * ((np.asarray(state) - low) / (high - low)) - 1
    return np.clip(normalized, -1.0, 1.0) if clip_normalized_proprio_enabled() else normalized
