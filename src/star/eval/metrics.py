"""Continual-learning metrics of one chain from end-of-stage evaluations (stage 0 = base on tasks 0-5,
stages 1-4 learn tasks 6-9).

  c[s][k] = success (%) on task k after stage s; s_k = 0 for tasks 0-5, k - 5 for tasks 6-9
  FWT = mean_k c[s_k][k]          (10 tasks)
  NBT = mean_{k<9} mean_{s>s_k} (c[s_k][k] - c[s][k])
  AUC = mean_k mean_{s>=s_k} c[s][k]

  python -m star.eval.metrics --runs-root RUNS_ROOT/<suite> [--out metrics.json]
  python -m star.eval.metrics --stage 0 base.json --stage 1 s1.json ... --stage 4 s4.json

--runs-root reads <dir>/base/eval/results.json and <dir>/stage<k>/eval/results.json (the layout of scripts/).
Each file is a star.eval.results output ({"tasks": {"<t>": {"episodes": n, "successes": m}}}).
"""
import argparse
import json
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

STAGES = 5          # 0 = base, 1-4 = continual stages
BASE_TASKS = 6


def r1(x):
    return float(Decimal(str(x)).quantize(Decimal("0.1"), ROUND_HALF_UP))


def first_stage(task):
    return 0 if task < BASE_TASKS else task - BASE_TASKS + 1


def metrics(stages):
    """stages: {s: {"<task>": {"episodes": n, "successes": m}}} for s = 0..4."""
    for s in range(STAGES):
        missing = set(range(BASE_TASKS + s)) - {int(t) for t, r in stages[s].items() if r}
        if missing:
            raise ValueError(f"stage {s}: no result for tasks {sorted(missing)}")
    c = lambda s, k: 100.0 * stages[s][str(k)]["successes"] / stages[s][str(k)]["episodes"]
    tasks = BASE_TASKS + STAGES - 1
    fwt = [c(first_stage(k), k) for k in range(tasks)]
    nbt = [sum(c(first_stage(k), k) - c(s, k) for s in range(first_stage(k) + 1, STAGES)) / (STAGES - 1 - first_stage(k))
           for k in range(tasks - 1)]
    auc = [sum(c(s, k) for s in range(first_stage(k), STAGES)) / (STAGES - first_stage(k)) for k in range(tasks)]
    old = {s: (sum(stages[s][str(k)]["successes"] for k in range(BASE_TASKS + s - 1)),
               sum(stages[s][str(k)]["episodes"] for k in range(BASE_TASKS + s - 1))) for s in range(1, STAGES)}
    return {"FWT": r1(sum(fwt) / len(fwt)), "NBT": r1(sum(nbt) / len(nbt)), "AUC": r1(sum(auc) / len(auc)),
            "old_task_success": {str(s): r1(100 * n / d) for s, (n, d) in old.items()},
            "new_task_success": {str(s): stages[s][str(BASE_TASKS + s - 1)]["successes"] for s in range(1, STAGES)},
            "per_task": {"FWT": [r1(x) for x in fwt], "NBT": [r1(x) for x in nbt], "AUC": [r1(x) for x in auc]}}


def load(paths):
    tasks = {}
    for path in paths:
        for task, result in json.loads(Path(path).read_text())["tasks"].items():
            if task in tasks:
                raise SystemExit(f"task {task} appears twice ({path})")
            tasks[task] = result
    return tasks


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-root", type=Path)
    ap.add_argument("--stage", nargs="+", action="append", default=[], metavar=("S", "FILE"))
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    stages = {}
    if args.runs_root:
        for s in range(STAGES):
            stages[s] = load([args.runs_root / ("base" if s == 0 else f"stage{s}") / "eval/results.json"])
    for item in args.stage:
        stages[int(item[0])] = load(item[1:])
    if sorted(stages) != list(range(STAGES)):
        ap.error(f"need stages 0-{STAGES - 1}, have {sorted(stages)}")
    result = metrics(stages)
    print("stage | " + " ".join(f"t{k:<3d}" for k in range(BASE_TASKS + STAGES - 1)))
    for s in range(STAGES):
        print(f"  {s}   | " + " ".join(f"{stages[s][str(k)]['successes']:<4d}" if stages[s].get(str(k)) else "  . "
                                    for k in range(BASE_TASKS + STAGES - 1)))
    print(f"FWT {result['FWT']}  NBT {result['NBT']}  AUC {result['AUC']}")
    if args.out:
        args.out.write_text(json.dumps({**result, "matrix": stages}, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
