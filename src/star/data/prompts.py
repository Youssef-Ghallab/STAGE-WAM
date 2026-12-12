"""Prompts of a stage's T5 extension cache: the new task's K phase prompts plus the previous task's (reused as the encoder check).

  python -m star.data.prompts --task 7 --reuse-task 6 --output prompts.json
"""

import argparse
import json
from pathlib import Path

from star import tasks


def stage_prompts(task, reuse_task):
    rows = []
    for t in (task, reuse_task):
        for phase in tasks.phases(t):
            rows.append({"task_id": t, "phase_id": phase, "prompt": tasks.phase_prompt(t, phase)})
    if len({r["prompt"] for r in rows}) != len(rows):
        raise AssertionError("Duplicate prompts")
    return rows

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", type=int, required=True)
    parser.add_argument("--reuse-task", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(stage_prompts(args.task, args.reuse_task), indent=1) + "\n")
    print(f"wrote {args.output}")
