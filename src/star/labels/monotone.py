"""Make the judge labels non-decreasing within each episode (phases only move forward), with K phases per task.

Runs of at most --sandwich-max-run frames between equal labels are filled first; then the monotone sequence closest to the labels
(change cost, tie-broken by the judge's phase probabilities, which must be present in DIR/judge/labels_v3_fewshot) is chosen.

  python -m star.labels.monotone LABELS/stride4 --sandwich-max-run 2   -> labeled_monotone.jsonl, monotone_summary.json
"""

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

from star import tasks
from star.labels.monotone_common import (
    CHANGE_COST,
    NEAREST_WEIGHT,
    agreement,
    sandwich_fill,
)


def monotone_fit(labels, probs, k):
    """Non-decreasing phases in 1..k with the fewest changed answered labels; ties -> highest judge log-probability."""
    n = len(labels)
    if n == 0:
        return []
    phases = range(1, k + 1)

    def cost(i, phase):
        change = 0.0 if labels[i] == 0 or labels[i] == phase else CHANGE_COST
        p = probs[i][phase - 1] if probs[i] is not None else 1.0 / k
        nearest = NEAREST_WEIGHT * abs(phase - labels[i]) if labels[i] else 0.0
        return change - math.log(max(p, 1e-6)) + nearest
    best = [[math.inf] * (k + 1) for _ in range(n)]
    back = [[0] * (k + 1) for _ in range(n)]
    for phase in phases:
        best[0][phase] = cost(0, phase)
    for i in range(1, n):
        running, arg = math.inf, 1
        for phase in phases:
            if best[i - 1][phase] < running:
                running, arg = best[i - 1][phase], phase
            best[i][phase] = running + cost(i, phase)
            back[i][phase] = arg
    phase = min(phases, key=lambda p: (best[n - 1][p], -p))
    path = [phase]
    for i in range(n - 1, 0, -1):
        phase = back[i][phase]
        path.append(phase)
    return path[::-1]

def relabel_episode(rows, probs, max_run):
    rows = sorted(rows, key=lambda r: r["source_frame"])
    k = tasks.num_phases(rows[0]["task_id"])
    observed = [r["judge_phase_id"] if r["judge_status"] == "ok" else 0 for r in rows]
    if any(v > k for v in observed):
        raise AssertionError(f"Judge phase above K={k} in {rows[0]['episode']}")
    filled, sandwiched = sandwich_fill(observed, max_run)
    fitted = monotone_fit(filled, [probs.get(r["sample_id"]) for r in rows], k)
    if any(b < a for a, b in zip(fitted, fitted[1:])):
        raise AssertionError(f"Non-monotone result in {rows[0]['episode']}")
    out = []
    for row, original, after_fill, final, was_sandwiched in zip(rows, observed, filled, fitted, sandwiched):
        if original == 0:
            reason = "filled_no_answer"
        elif final == original:
            reason = "unchanged"
        elif was_sandwiched and final == after_fill:
            reason = "sandwich_fill"
        elif final > original:
            reason = "monotone_raise"
        else:
            reason = "monotone_lower"
        out.append(dict(row, judge_phase_id_before_fit=after_fill or None, judge_phase_id_monotone=final, judge_monotone_reason=reason))
    return out

def load_probs(root):
    probs = {}
    for path in sorted((root / "judge" / "labels_v3_fewshot").glob("labels_shard*.jsonl")):
        for line in open(path):
            record = json.loads(line)
            value = record.get("qwen_probs")
            if value is not None and record.get("answer_status", "ok") == "ok":
                k = tasks.num_phases(record["task_id"])
                if len(value) != k + 1:
                    raise ValueError(f"{record['sample_id']}: {len(value)} probabilities for K={k}")
                probs[record["sample_id"]] = [float(v) for v in value[1:k + 1]]
    return probs

def process(root, max_run):
    rows = [json.loads(line) for line in open(root / "labeled.jsonl") if line.strip()]
    probs = load_probs(root)
    if not probs:   # without them the tie-break silently changes (85 of 25,496 frames differ on LIBERO-Long)
        raise FileNotFoundError(f"no judge probabilities in {root / 'judge' / 'labels_v3_fewshot'}/labels_shard*.jsonl")
    episodes = defaultdict(list)
    for row in rows:
        episodes[row["episode"]].append(row)
    relabelled = []
    for episode in sorted(episodes):
        relabelled += relabel_episode(episodes[episode], probs, max_run)
    for row in relabelled:
        row["judge_phase_id_original"] = row["judge_phase_id"] if row["judge_status"] == "ok" else None

    def write(path, subset):
        tmp = path.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(r) + "\n" for r in subset))
        tmp.replace(path)
    write(root / "labeled_monotone.jsonl", relabelled)
    for split in ("train", "dev", "test"):
        write(root / f"{split}_labeled_monotone.jsonl", [r for r in relabelled if r["split"] == split])
    reasons = Counter(r["judge_monotone_reason"] for r in relabelled)
    by_task = {}
    for task in sorted({r["task_id"] for r in relabelled}):
        k = tasks.num_phases(task)
        subset = [r for r in relabelled if r["task_id"] == task]
        eps = defaultdict(list)
        for r in subset:
            eps[r["episode"]].append(r)
        ordered = {e: sorted(v, key=lambda r: r["source_frame"]) for e, v in eps.items()}
        answered = [r for r in subset if r["judge_phase_id_original"]]
        by_task[str(task)] = {
            "num_phases": k, "frames": len(subset), "episodes": len(eps),
            "reasons": dict(Counter(r["judge_monotone_reason"] for r in subset)),
            "changed_fraction": sum(r["judge_monotone_reason"] != "unchanged" for r in subset) / len(subset),
            "changed_fraction_of_answered": (sum(r["judge_monotone_reason"] in ("sandwich_fill", "monotone_raise", "monotone_lower")
                                                 for r in answered) / len(answered)) if answered else None,
            "episodes_with_decrease_before": sum(any(b < a for a, b in zip(
                [r["judge_phase_id_original"] for r in v if r["judge_phase_id_original"]],
                [r["judge_phase_id_original"] for r in v if r["judge_phase_id_original"]][1:])) for v in ordered.values()),
            "episodes_not_starting_at_phase_1": sum(v[0]["judge_phase_id_monotone"] != 1 for v in ordered.values()),
            "episodes_not_ending_at_last_phase": sum(v[-1]["judge_phase_id_monotone"] != k for v in ordered.values()),
            "phases_absent_after_monotone": [p for p in range(1, k + 1) if not any(r["judge_phase_id_monotone"] == p for r in subset)],
            "agreement_with_time_phase_original": agreement(subset, "judge_phase_id_original"),
            "agreement_with_time_phase_monotone": agreement(subset, "judge_phase_id_monotone"),
            "change_size": dict(Counter(abs(r["judge_phase_id_monotone"] - r["judge_phase_id_original"]) for r in answered))}
    summary = {
        "note": "Monotone post-processing of the Qwen judge labels (K phases per task); original labels kept. Neither the judge nor the "
                "time-based phase is ground truth. 'agreement_with_time_phase' compares with phase_id = time-based bin (K equal bins).",
        "rules": {"sandwich_max_run": max_run, "sandwich_max_run_per_task": {},
                  "fit": "fewest changed answered labels subject to non-decreasing phase in 1..K; ties by highest judge log-probability; "
                         "no-answer frames free"},
        "source_sha256": hashlib.sha256((root / "labeled.jsonl").read_bytes()).hexdigest(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "frames": len(relabelled), "episodes": len(episodes), "reasons": dict(reasons),
        "changed_fraction": sum(v for k2, v in reasons.items() if k2 != "unchanged") / len(relabelled),
        "agreement_with_time_phase_original": agreement(relabelled, "judge_phase_id_original"),
        "agreement_with_time_phase_monotone": agreement(relabelled, "judge_phase_id_monotone"),
        "by_task": by_task}
    (root / "monotone_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("datasets", nargs="+", type=Path)
    parser.add_argument("--sandwich-max-run", type=int, default=2)
    args = parser.parse_args()
    for root in args.datasets:
        summary = process(root, args.sandwich_max_run)
        print(json.dumps({k: summary[k] for k in ("frames", "episodes", "reasons", "changed_fraction",
                                                   "agreement_with_time_phase_original", "agreement_with_time_phase_monotone")}, indent=1))

if __name__ == "__main__":
    main()
