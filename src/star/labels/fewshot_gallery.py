"""Few-shot reference frames for the phase judge: one reference per task x phase, from TRAINING demos only.

  candidates  per cell, frames offered from gripper-command and object-motion events (offers, not labels)
  selection   turn a human pick (task -> phase -> sample_id) into the confirmed selection file (configs/fewshot/<suite>.json)
  localize    extract the confirmed references' JPEG bytes from the demos and check each against its recorded sha256

  python -m star.labels.fewshot_gallery localize --selection configs/fewshot/libero_10.json --demos libero_10_regen --output DIR
"""

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import h5py
import numpy as np

from star import tasks
from star.labels.gallery_common import demo_number, jpeg_bytes, read_rows

OFFER_SOURCE = "gripper command + object motion events (which frames are offered only; not a label)"

TWO_OBJECT_INDEX = {0: (0, 2), 1: (1, 6), 4: (0, 2), 6: (0, 3), 7: (0, 1), 8: (1, 0)}

MOVE = 0.03        # metres from the start position = the object has started to move

LIFT_PAD = 6       # frames after the motion onset that still count as "grasping and lifting"

PLACE = 12         # frames before the release that count as "lowering / placing"

AFTER = 4          # frames after the release that still count as placing

def object_positions(states, k=None):
    """(T, k, 3) free-object positions from the flattened MuJoCo state [time, 9 robot qpos, 7 per free object, ..., qvel].
    Without k, the count is estimated as if qpos and qvel had equal length (a lower bound when free joints exist): enough for the
    single-object tasks; the two-object tasks pass their known indices."""
    if k is None:
        k = ((states.shape[1] - 1) // 2 - 9) // 7
    return np.stack([states[:, 10 + 7 * i: 13 + 7 * i] for i in range(k)], 1)

def events(demo, k=None):
    actions, states = demo["actions"][:], demo["states"][:]
    closed = actions[:, -1] > 0
    closes = [i for i in range(1, len(closed)) if closed[i] and not closed[i - 1]]
    opens = [i for i in range(1, len(closed)) if closed[i - 1] and not closed[i]]
    pos = object_positions(states, k)
    moved = np.linalg.norm(pos - pos[0], axis=2) > MOVE
    onset = {i: int(np.argmax(moved[:, i])) for i in range(pos.shape[1]) if moved[:, i].any()}
    final = np.linalg.norm(pos[-1] - pos[0], axis=1)
    return dict(T=len(actions), closes=closes, opens=opens, onset=onset, final=final)

def object_count(task_id):
    return max(TWO_OBJECT_INDEX[task_id]) + 1 if task_id in TWO_OBJECT_INDEX else None

def _grasp(ev, onset):
    return max([c for c in ev["closes"] if c <= onset], default=None)

def _release(ev, onset):
    return min([o for o in ev["opens"] if o > onset], default=None)

def windows(task_id, ev):
    """[(start, end)] per bin 1..K (end exclusive) for one demo, or None when the events do not fit the task's pattern."""
    T = ev["T"]
    if task_id in TWO_OBJECT_INDEX:
        a, b = TWO_OBJECT_INDEX[task_id]
        if a not in ev["onset"] or b not in ev["onset"]:
            return None
        oa, ob = ev["onset"][a], ev["onset"][b]
        ga, gb, ra = _grasp(ev, oa), _grasp(ev, ob), _release(ev, oa)
        rb = _release(ev, ob) or T
        if None in (ga, gb, ra):
            return None
        cuts = [0, ga, oa + LIFT_PAD, ra - PLACE, ra + AFTER, gb, ob + LIFT_PAD, min(rb, T) - PLACE, T]
    else:
        obj = int(np.argmax(ev["final"]))
        if obj not in ev["onset"]:
            return None
        o = ev["onset"][obj]
        g, r = _grasp(ev, o), _release(ev, o)
        if g is None:
            return None
        if task_id == 2:
            c1 = ev["closes"][0] if ev["closes"] else None
            o1 = min([x for x in ev["opens"] if c1 is not None and x > c1], default=None)
            if c1 is None or o1 is None or o1 >= g:
                return None
            cuts = [0, c1, o1, g, o + LIFT_PAD, (r or T) - PLACE, T]
        elif task_id in (3, 9):
            if r is None:
                return None
            rest = r + AFTER + (T - r - AFTER) // 3
            cuts = [0, g, o + LIFT_PAD, r - PLACE, r + AFTER, rest, T]
        else:   # task 5: the book is still held at the end
            s = o + LIFT_PAD + 2
            cuts = [0, int(0.6 * g), g, s, s + (T - s) // 3, s + 2 * (T - s) // 3, T]
    if len(cuts) != tasks.num_phases(task_id) + 1 or any(b <= a for a, b in zip(cuts, cuts[1:])):
        return None
    return list(zip(cuts, cuts[1:]))

def reference_pool(frames):
    """{task_id: episode ids allowed to supply references} = odd positions of the train episodes, by demo number (as for Object)."""
    episodes = defaultdict(dict)
    for f in frames:
        if f["split"] == "train":
            episodes[f["task_id"]][f["episode"]] = demo_number(f["source_demo"])
    return {task: {e for i, (e, _) in enumerate(sorted(eps.items(), key=lambda kv: kv[1])) if i % 2 == 1}
            for task, eps in episodes.items()}

def candidates(args):
    if tasks.SUITE != "libero_10":
        raise SystemExit(f"candidates: the event windows are written for LIBERO-Long; {tasks.SUITE} ships a confirmed selection (configs/fewshot/)")
    frames = read_rows(args.frames)
    pool = reference_pool(frames)
    by_episode = defaultdict(dict)
    for f in frames:
        if f["split"] == "train" and f["episode"] in pool[f["task_id"]]:
            by_episode[f["episode"]][f["source_frame"]] = f
    wins, skipped, handles = {}, defaultdict(list), {}
    for episode, rows in by_episode.items():
        any_row = next(iter(rows.values()))
        h = handles.setdefault(any_row["source_hdf5"], h5py.File(any_row["source_hdf5"], "r"))
        w = windows(any_row["task_id"], events(h["data"][any_row["source_demo"]], object_count(any_row["task_id"])))
        if w is None:
            skipped[any_row["task_id"]].append(episode)
        else:
            wins[episode] = w
    chosen, summary = [], {}
    for task_id in sorted(tasks.TASKS):
        episodes = sorted((e for e in wins if by_episode[e][0]["task_id"] == task_id), key=lambda e: demo_number(e.split("/")[1]))
        for phase in range(1, tasks.num_phases(task_id) + 1):
            per_episode = {}
            for e in episodes:
                start, end = wins[e][phase - 1]
                centre = (start + end - 1) / 2
                spaced = []
                for fr in sorted(range(start, end), key=lambda fr: (abs(fr - centre), fr)):
                    rel = (fr - start) / max(end - 1 - start, 1)
                    if 0.2 <= rel <= 0.8 or end - start <= 5:
                        if all(abs(fr - g) >= args.min_gap for g in spaced):
                            spaced.append(fr)
                per_episode[e] = [(abs(fr - centre) / max(end - start, 1), fr, (fr - start) / max(end - 1 - start, 1), start, end) for fr in spaced]
            order = sorted((e for e in per_episode if per_episode[e]), key=lambda e: (per_episode[e][0][0], e))
            picked, depth = [], 0
            while len(picked) < args.per_cell and any(len(per_episode[e]) > depth for e in order):
                for e in order:
                    if len(per_episode[e]) > depth and len(picked) < args.per_cell:
                        picked.append((e, per_episode[e][depth]))
                depth += 1
            if not picked:
                raise ValueError(f"No candidates for task {task_id} phase {phase}")
            best = min(picked, key=lambda p: (p[1][0], p[0]))
            for rank, (e, (dist, fr, rel, start, end)) in enumerate(picked):
                chosen.append({**by_episode[e][fr], "cell": [task_id, phase], "window": [start, end], "window_position": round(rel, 3),
                               "offer_source": OFFER_SOURCE, "candidate_rank": rank, "suggested": (e, fr) == (best[0], best[1][1])})
            summary[f"{task_id}:{phase}"] = {"candidates": len(picked), "pool_episodes_with_window": len(order),
                                             "suggested": by_episode[best[0]][best[1][1]]["sample_id"]}
    out = args.output
    (out / "images").mkdir(parents=True, exist_ok=True)
    for row in chosen:
        h = handles.setdefault(row["source_hdf5"], h5py.File(row["source_hdf5"], "r"))
        demo = h["data"][row["source_demo"]]
        for field, key, suffix in (("agent_image", "obs/agentview_rgb_jpeg", "agent"), ("wrist_image", "obs/eye_in_hand_rgb_jpeg", "wrist")):
            content = jpeg_bytes(demo[key], row["source_frame"])
            if hashlib.sha256(content).hexdigest() != row["primary_image_sha256" if suffix == "agent" else "wrist_image_sha256"]:
                raise AssertionError(f"Image bytes differ from the frames manifest: {row['sample_id']} {suffix}")
            path = out / "images" / f"{row['sample_id']}_{suffix}.jpg"
            path.write_bytes(content)
            row[field] = str(path)
    for h in handles.values():
        h.close()
    (out / "candidates.jsonl").write_text("".join(json.dumps(f, sort_keys=True) + "\n" for f in chosen))
    (out / "candidates_summary.json").write_text(json.dumps({
        "rule": (f"train frames of reference-pool episodes only (odd positions of the train episodes by demo number); per demo one window "
                 f"per semantic bin from {OFFER_SOURCE}; frames in the middle 60% of the window, nearest its centre first, round-robin over "
                 f"episodes, >= {args.min_gap} frames apart inside an episode, up to {args.per_cell} per cell; suggestion = nearest the centre"),
        "frames_sha256": hashlib.sha256(Path(args.frames).read_bytes()).hexdigest(), "texts_sha256": tasks.texts_sha256(),
        "pool_episodes_without_windows": {str(k): v for k, v in skipped.items()}, "cells": summary}, indent=1, sort_keys=True) + "\n")
    print(f"{len(chosen)} candidates over {len(summary)} cells; pool episodes skipped (events did not fit): "
          f"{ {k: len(v) for k, v in skipped.items()} }")

def selection(args):
    """Turn the picks (task -> phase -> sample_id) into the confirmed reference file. Run only after the user has confirmed."""
    rows = {r["sample_id"]: r for r in read_rows(args.candidates)}
    picked = json.loads(Path(args.picked).read_text())
    picked = picked.get("selection", picked)
    record = {"status": "confirmed by user", "confirmed_on": args.confirmed_on, "suite": tasks.SUITE, "texts_sha256": tasks.texts_sha256(),
              "offer_source": OFFER_SOURCE, "selection": {}, "image_sha256": {}, "episodes": {}}
    for task in sorted(picked, key=int):
        k = tasks.num_phases(int(task))
        if sorted(picked[task], key=int) != [str(p) for p in range(1, k + 1)]:
            raise ValueError(f"Task {task} needs one reference per phase 1..{k}")
        record["selection"][task] = {}
        for phase in sorted(picked[task], key=int):
            row = rows[picked[task][phase]]
            if row["cell"] != [int(task), int(phase)]:
                raise ValueError(f"{row['sample_id']} is a candidate of cell {row['cell']}, not task {task} phase {phase}")
            record["selection"][task][phase] = {k2: row[k2] for k2 in ("sample_id", "episode", "source_demo", "source_frame", "progress",
                                                                        "agent_image", "wrist_image")}
            record["image_sha256"][f"{task}:{phase}"] = {"agent_image": row["primary_image_sha256"], "wrist_image": row["wrist_image_sha256"]}
        record["episodes"][task] = sorted({v["episode"] for v in record["selection"][task].values()})
    if sorted(record["selection"], key=int) != [str(t) for t in sorted(tasks.TASKS)]:
        raise ValueError("Every task needs references")
    Path(args.output).write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
    print(f"wrote {args.output}: {sum(len(v) for v in record['selection'].values())} references over {len(record['selection'])} tasks")

def localize(args):
    """Write the confirmed references' JPEG bytes from the demos (configs/fewshot/<suite>.json stores relative image paths) and
    a selection file with absolute paths; every image is checked against its recorded sha256."""
    record = json.loads(Path(args.selection).read_text())
    out = Path(args.output)
    (out / "images").mkdir(parents=True, exist_ok=True)
    for task, phases in record["selection"].items():
        with h5py.File(Path(args.demos) / tasks.hdf5_name(int(task)), "r") as handle:
            for phase, ref in phases.items():
                demo = handle["data"][ref["source_demo"]]
                for field, key in (("agent_image", "obs/agentview_rgb_jpeg"), ("wrist_image", "obs/eye_in_hand_rgb_jpeg")):
                    content = jpeg_bytes(demo[key], ref["source_frame"])
                    if hashlib.sha256(content).hexdigest() != record["image_sha256"][f"{task}:{phase}"][field]:
                        raise AssertionError(f"{ref['sample_id']} {field}: demo bytes differ from the confirmed reference")
                    path = out / ref[field]
                    path.write_bytes(content)
                    ref[field] = str(path.resolve())
    (out / "fewshot_selection.json").write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
    print(f"wrote {out / 'fewshot_selection.json'}: {sum(len(v) for v in record['selection'].values())} references, images verified")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    c = sub.add_parser("candidates")
    c.add_argument("--frames", type=Path, required=True)
    c.add_argument("--output", type=Path, required=True)
    c.add_argument("--per-cell", type=int, default=6)
    c.add_argument("--min-gap", type=int, default=6)
    s = sub.add_parser("selection")
    s.add_argument("--candidates", type=Path, required=True)
    s.add_argument("--picked", type=Path, required=True)
    s.add_argument("--output", type=Path, required=True)
    s.add_argument("--confirmed-on", required=True)
    loc = sub.add_parser("localize", help="extract the confirmed reference images from the demos")
    loc.add_argument("--selection", type=Path, required=True)
    loc.add_argument("--demos", type=Path, required=True)
    loc.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    {"candidates": candidates, "selection": selection, "localize": localize}[args.command](args)

if __name__ == "__main__":
    main()
