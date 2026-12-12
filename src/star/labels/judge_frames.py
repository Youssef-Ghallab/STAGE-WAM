"""Frames for the phase judge: every STRIDE-th frame (default 4) of every demonstration, with third-person and wrist JPEG bytes.

  python -m star.labels.judge_frames --frames LABELS/frames.jsonl --output LABELS/stride4
"""

import argparse
import hashlib
import json
from pathlib import Path

import h5py

from star import tasks


def sha256_bytes(content):
    return hashlib.sha256(content).hexdigest()

def jpeg_bytes(dataset, frame):
    value = dataset[frame]
    return value if isinstance(value, bytes) else value.tobytes()

def build(frames_path, out, stride):
    rows = [json.loads(line) for line in Path(frames_path).read_text().splitlines() if line.strip()]
    rows = [r for r in rows if r["source_frame"] % stride == 0]
    by_episode = {}
    for r in rows:
        by_episode.setdefault(r["episode"], []).append(r)
    for episode, members in by_episode.items():
        expected = list(range(0, members[0]["num_frames"], stride))
        if [m["source_frame"] for m in sorted(members, key=lambda m: m["source_frame"])] != expected:
            raise AssertionError(f"{episode}: frames are not every {stride}th")
    # interleave episodes so that `frames[shard::n]` gives every shard a similar mix of tasks and lengths
    ordered = sorted(rows, key=lambda r: (r["source_frame"], r["task_id"], r["source_demo"]))
    (out / "judge").mkdir(parents=True, exist_ok=True)
    handles, judge_frames, labeling_rows = {}, [], []
    for r in ordered:
        h = handles.setdefault(r["source_hdf5"], h5py.File(r["source_hdf5"], "r"))
        demo = h["data"][r["source_demo"]]
        stem = out / "judge/images" / f"task_{r['task_id']}" / r["source_demo"] / f"frame_{r['source_frame']:04d}"
        stem.parent.mkdir(parents=True, exist_ok=True)
        paths = {}
        for key, field, suffix in (("obs/agentview_rgb_jpeg", "primary_image_sha256", "agent"), ("obs/eye_in_hand_rgb_jpeg", "wrist_image_sha256", "wrist")):
            content = jpeg_bytes(demo[key], r["source_frame"])
            if sha256_bytes(content) != r[field]:
                raise AssertionError(f"Image bytes differ from the frames manifest: {r['sample_id']} {suffix}")
            path = Path(f"{stem}_{suffix}.jpg")
            path.write_bytes(content)
            paths[suffix] = str(path)
        labeling_rows.append({**r, "phase_id": r["time_phase_id"], "phase_id_source": "time", "geometry_phase_id": None, "geometry_progress": None})
        judge_frames.append({"sample_id": r["sample_id"], "set": "%s_stride%d" % (tasks.EPISODE_PREFIX, stride), "split": r["split"], "task_id": r["task_id"],
                             "task_description": r["task_description"], "episode": r["episode"], "source_frame": r["source_frame"],
                             "agent_image": paths["agent"], "agent_image_sha256": r["primary_image_sha256"],
                             "wrist_image": paths["wrist"], "wrist_image_sha256": r["wrist_image_sha256"],
                             "geometry_phase_id": None, "geometry_progress": None,
                             # held for analysis only; never placed in the prompt, never copied into label records
                             "time_phase_id": r["time_phase_id"], "progress": r["progress"], "progress_source": "time"})
    for h in handles.values():
        h.close()
    (out / "rows.jsonl").write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in labeling_rows))
    (out / "judge/frames_wrist.jsonl").write_text("".join(json.dumps(f, sort_keys=True) + "\n" for f in judge_frames))
    manifest = {"stride": stride, "rows": len(labeling_rows), "episodes": len(by_episode),
                "by_split": {s: sum(r["split"] == s for r in labeling_rows) for s in sorted({r["split"] for r in labeling_rows})},
                "by_task": {str(t): sum(r["task_id"] == t for r in labeling_rows) for t in sorted({r["task_id"] for r in labeling_rows})},
                "frames_sha256": hashlib.sha256(Path(frames_path).read_bytes()).hexdigest(),
                "rows_sha256": hashlib.sha256((out / "rows.jsonl").read_bytes()).hexdigest(),
                "frames_wrist_sha256": hashlib.sha256((out / "judge/frames_wrist.jsonl").read_bytes()).hexdigest()}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
    return manifest

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--stride", type=int, default=4)
    args = ap.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Use a new output directory: {args.output}")
    manifest = build(args.frames, args.output, args.stride)
    print(json.dumps({k: manifest[k] for k in ("rows", "episodes", "by_split")}))

if __name__ == "__main__":
    main()
