"""Dense phase labels: every frame takes the monotone label of the nearest labelled (stride-4) frame of its episode.

  python -m star.labels.dense --frames LABELS/frames.jsonl --labels LABELS/stride4/labeled_monotone.jsonl --output LABELS/long_dense
"""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from star import tasks


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]

def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def nearest_label(labels, frame):
    """labels: sorted [(frame, record)]; the nearest labelled frame, ties to the earlier one (as prepare_judge_labels.nearest_label)."""
    return min(labels, key=lambda item: (abs(item[0] - frame), item[0]))

def densify(frames, judge):
    by_episode = defaultdict(list)
    for record in judge:
        by_episode[record["episode"]].append((record["source_frame"], record))
    for episode, labels in by_episode.items():
        labels.sort(key=lambda item: item[0])
        phases = [int(r["judge_phase_id_monotone"]) for _, r in labels]
        if any(b < a for a, b in zip(phases, phases[1:])):
            raise AssertionError(f"Judge labels are not monotone in {episode}")
    out = []
    for row in frames:
        labels = by_episode.get(row["episode"])
        if not labels:
            raise ValueError(f"No judge labels for {row['episode']}")
        if labels[0][1]["split"] != row["split"]:
            raise AssertionError(f"Split mismatch for {row['episode']}")
        frame, source = nearest_label(labels, row["source_frame"])
        phase = int(source["judge_phase_id_monotone"])
        out.append(dict(row, phase_id=phase, phase_id_source="judge_monotone_densified", phase_description=tasks.phase_descriptions(row["task_id"])[phase - 1],
                        prompt=tasks.phase_prompt(row["task_id"], phase), judge_label_frame=frame, judge_label_distance=abs(frame - row["source_frame"]),
                        judge_label_reason=source["judge_monotone_reason"]))
    return out

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", type=Path, required=True)
    ap.add_argument("--labels", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Use a new output directory: {args.output}")
    dense = densify(read_rows(args.frames), read_rows(args.labels))
    episodes = defaultdict(list)
    for row in dense:
        episodes[row["episode"]].append(row)
    for episode, rows in episodes.items():
        phases = [r["phase_id"] for r in sorted(rows, key=lambda r: r["source_frame"])]
        if any(b < a for a, b in zip(phases, phases[1:])):
            raise AssertionError(f"Dense labels are not monotone in {episode}")
    cells = Counter(f"{r['task_id']}:{r['phase_id']}" for r in dense)
    expected = sum(tasks.num_phases(t) for t in tasks.TASKS)
    if len(cells) != expected:
        raise ValueError(f"Judge labels cover {len(cells)} of {expected} task/phase cells (K phases per task)")
    args.output.mkdir(parents=True)
    write = lambda name, rows: (args.output / name).write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    write("dense_labeled.jsonl", dense)
    write("train_dense.jsonl", [r for r in dense if r["split"] == "train"])
    write("dev_dense.jsonl", [r for r in dense if r["split"] == "dev"])
    n = len(dense)
    manifest = {
        "rows": n, "episodes": len(episodes), "by_split": dict(Counter(r["split"] for r in dense)),
        "cell_counts": dict(sorted(cells.items(), key=lambda kv: tuple(map(int, kv[0].split(":"))))),
        "label_distance": dict(sorted(Counter(r["judge_label_distance"] for r in dense).items())),
        "label_distance_max": max(r["judge_label_distance"] for r in dense),
        "agreement_with_time_phase": {"exact": sum(r["phase_id"] == r["time_phase_id"] for r in dense) / n,
                                      "within_one": sum(abs(r["phase_id"] - r["time_phase_id"]) <= 1 for r in dense) / n},
        "phase_rule": "monotone judge phase of the nearest stride-4 labelled frame of the same episode, ties to the earlier frame",
        "frames_sha256": sha256(args.frames), "labels_sha256": sha256(args.labels), "script_sha256": sha256(Path(__file__)),
        "phase_texts_sha256": tasks.texts_sha256(),
        "note": "Judge labels come from a VLM reading two camera views; the time-based phase is kept only for comparison. Neither is ground truth.",
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(json.dumps({k: manifest[k] for k in ("rows", "episodes", "by_split", "label_distance", "agreement_with_time_phase")}, indent=1))

if __name__ == "__main__":
    main()
