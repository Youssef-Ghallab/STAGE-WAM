"""Frame manifest: one row per frame of every demonstration of the suite, with its split, progress and equal-time phase.

  python -m star.labels.frames --episodes LABELS/split/episodes.jsonl --output LABELS/frames.jsonl
"""

import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np

from star.data.common import frame_bytes
from star.tasks import EPISODE_PREFIX, TASKS, num_phases, phase_descriptions, phase_prompt


def time_phase(progress, k):
    """Equal-width time bins 1..k of progress in [0, 100]; 100 joins bin k."""
    return np.minimum(k, 1 + np.floor(np.asarray(progress) * k / 100.0)).astype(int)

def episode_rows(handle, episode):
    demo = handle["data"][episode["source_demo"]]
    length = episode["num_frames"]
    agent, wrist = demo["obs/agentview_rgb_jpeg"], demo["obs/eye_in_hand_rgb_jpeg"]
    if not (len(agent) == len(wrist) == len(demo["actions"]) == length):
        raise ValueError(f"Unaligned frames in {episode['episode']}")
    progress = 100.0 * np.arange(length) / max(length - 1, 1)
    phase = time_phase(progress, num_phases(episode["task_id"]))
    task_id, name = episode["task_id"], episode["source_demo"]
    for frame in range(length):
        yield {"task_id": task_id, "task_description": TASKS[task_id], "source_hdf5": episode["source_hdf5"], "source_demo": name,
               "episode": episode["episode"], "split": episode["split"], "source_frame": frame,
               "sample_id": f"{EPISODE_PREFIX}_{task_id}_{name}_frame_{frame:04d}", "num_frames": length,
               "progress": round(float(progress[frame]), 4), "progress_source": "time", "time_phase_id": int(phase[frame]),
               "time_phase_description": phase_descriptions(task_id)[int(phase[frame]) - 1],
               "prompt": phase_prompt(task_id, int(phase[frame])),
               "primary_image_sha256": hashlib.sha256(frame_bytes(agent, frame)).hexdigest(),
               "wrist_image_sha256": hashlib.sha256(frame_bytes(wrist, frame)).hexdigest(), "image_orientation": "source_hdf5_no_flip"}

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--episodes", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Use a new output file: {args.output}")
    episodes = [json.loads(line) for line in args.episodes.read_text().splitlines() if line.strip()]
    count = 0
    with args.output.open("w") as out:
        by_file = {}
        for episode in episodes:
            by_file.setdefault(episode["source_hdf5"], []).append(episode)
        for path, members in by_file.items():
            with h5py.File(path, "r") as handle:
                for episode in members:
                    for row in episode_rows(handle, episode):
                        out.write(json.dumps(row, sort_keys=True) + "\n")
                        count += 1
            print(f"{Path(path).name[:60]}: {len(members)} episodes", flush=True)
    print(f"{count} frames ({sum(e['num_frames'] for e in episodes)} expected); wrote {args.output}")

if __name__ == "__main__":
    main()
