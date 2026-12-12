"""Count successes in the evaluator's per-task logs and write results.json.

  python -m star.eval.results --logs DIR --tasks 0-6 --out results.json [--label TEXT]

Reads each task's `Total episodes: N` / `Total successes: M` lines (the last pair in eval_task<t>.log). A task without them
is recorded as null and the exit code is 1, so a partial evaluation is never mistaken for a complete one.
"""
import argparse
import json
import re
import sys
from pathlib import Path


def parse_range(text):
    lo, _, hi = text.partition("-")
    return list(range(int(lo), int(hi or lo) + 1))


def count(log):
    text = log.read_text(errors="replace") if log.exists() else ""
    episodes = re.findall(r"^Total episodes: (\d+)", text, re.M)
    successes = re.findall(r"^Total successes: (\d+)", text, re.M)
    return {"episodes": int(episodes[-1]), "successes": int(successes[-1])} if episodes and successes else None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--logs", type=Path, required=True)
    ap.add_argument("--tasks", required=True, help="LO-HI")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--label", default="")
    args = ap.parse_args(argv)
    tasks = {str(t): count(args.logs / f"eval_task{t}.log") for t in parse_range(args.tasks)}
    record = {"label": args.label, "tasks": tasks, "complete": all(tasks.values()),
              "note": "automated count from the evaluator logs"}
    args.out.write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps({t: (r and r["successes"]) for t, r in tasks.items()}))
    return 0 if record["complete"] else 1


if __name__ == "__main__":
    sys.exit(main())
