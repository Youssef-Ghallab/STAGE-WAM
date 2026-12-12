"""Merge the Qwen judge labels into the labelling rows -> labeled training data (LIBERO-Long phase texts).

Adds judge fields next to the geometry fields; nothing is overwritten:
  judge_phase_id, judge_phase_description, judge_prompt   (training prompt text for the judge's phase)
  judge_status  ok | no_answer | missing                   (missing = not labeled yet; never silently dropped)
  judge_generated_tokens, judge_hit_token_limit, judge_query_shares_reference_episode, judge_query_is_reference
  judge_reasoning_file                                     (thinking_shard*.jsonl holding this row's reasoning)
Writes labeled.jsonl (all rows), train_labeled.jsonl / dev_labeled.jsonl / test_labeled.jsonl (judge_status == ok
only; dev/test are evaluation-only) and merge_summary.json. Agreement with geometry is labeler consistency, not accuracy.

  python -m star.labels.merge --rows ROWS.jsonl --labels LABEL_DIR --output OUT_DIR
"""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from star.tasks import phase_descriptions, phase_prompt


def read_rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rows", type=Path, required=True)
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = read_rows(args.rows)
    labels, source_file, meta = {}, {}, None
    for path in sorted(args.labels.glob("labels_shard*.jsonl")):
        thinking = path.with_name(path.name.replace("labels_", "thinking_"))
        for record in read_rows(path):
            if record["sample_id"] in labels:
                raise ValueError(f"Duplicate judge label: {record['sample_id']}")
            labels[record["sample_id"]] = record
            source_file[record["sample_id"]] = str(thinking) if thinking.exists() else None
            keys = ("prompt_variant", "model_revision", "resize", "thinking", "reasoning_effort", "max_new_tokens",
                    "seed", "fewshot_selection_sha256", "script_sha256")
            current = {k: record.get(k) for k in keys}
            if meta is None:
                meta = current
            elif current != meta:
                raise ValueError(f"Judge settings differ across labels: {current} vs {meta}")
    unknown = set(labels) - {r["sample_id"] for r in rows}
    if unknown:
        raise ValueError(f"{len(unknown)} judge labels match no row, e.g. {sorted(unknown)[:3]}")
    merged = []
    for row in rows:
        record = labels.get(row["sample_id"])
        out = dict(row)
        if record is None:
            out.update(judge_status="missing", judge_phase_id=None, judge_phase_description=None, judge_prompt=None)
        else:
            status = record.get("answer_status", "ok")
            phase = record["qwen_phase_forced"] if status == "ok" else None
            out.update(judge_status=status, judge_phase_id=phase,
                       judge_phase_description=phase_descriptions(row["task_id"])[phase - 1] if phase else None,
                       judge_prompt=phase_prompt(row["task_id"], phase) if phase else None,
                       judge_generated_tokens=record.get("generated_tokens"),
                       judge_hit_token_limit=record.get("hit_token_limit"),
                       judge_query_shares_reference_episode=record.get("query_shares_reference_episode"),
                       judge_query_is_reference=record.get("query_is_reference"),
                       judge_reasoning_file=source_file[row["sample_id"]])
        merged.append(out)
    args.output.mkdir(parents=True, exist_ok=True)
    write = lambda path, items: path.write_text("".join(json.dumps(i) + "\n" for i in items))
    write(args.output / "labeled.jsonl", merged)
    for split in ("train", "dev", "test"):
        write(args.output / f"{split}_labeled.jsonl", [r for r in merged if r["split"] == split and r["judge_status"] == "ok"])
    ok = [r for r in merged if r["judge_status"] == "ok"]
    agree = lambda items: float(np.mean([r["judge_phase_id"] == r["phase_id"] for r in items])) if items else None
    within = lambda items: float(np.mean([abs(r["judge_phase_id"] - r["phase_id"]) <= 1 for r in items])) if items else None
    by = defaultdict(list)
    for r in ok:
        by[(r["task_id"], r["split"])].append(r)
    summary = {
        "note": "judge_phase_id is Qwen3.8-27B's label; phase_id is the geometry heuristic. Neither is ground truth.",
        "rows": len(rows), "labeled": len(labels), "status": dict(Counter(r["judge_status"] for r in merged)),
        "complete": len(labels) == len(rows), "judge_settings": meta,
        "agreement_with_geometry": {"exact": agree(ok), "within_one": within(ok)},
        "by_task_split": {f"{t}:{s}": {"n": len(v), "exact": agree(v), "within_one": within(v)} for (t, s), v in sorted(by.items())},
        "judge_phase_counts_by_task": {str(t): dict(sorted(Counter(r["judge_phase_id"] for r in ok if r["task_id"] == t).items()))
                                       for t in sorted({r["task_id"] for r in ok})},
        "flags": {"query_shares_reference_episode": sum(bool(r.get("judge_query_shares_reference_episode")) for r in ok),
                  "query_is_reference": sum(bool(r.get("judge_query_is_reference")) for r in ok),
                  "hit_token_limit": sum(bool(r.get("judge_hit_token_limit")) for r in ok)},
        "rows_sha256": hashlib.sha256(args.rows.read_bytes()).hexdigest(),
        "outputs": ["labeled.jsonl", "train_labeled.jsonl", "dev_labeled.jsonl", "test_labeled.jsonl"],
    }
    (args.output / "merge_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: summary[k] for k in ("rows", "labeled", "status", "complete", "agreement_with_geometry")}))


if __name__ == "__main__":
    main()
