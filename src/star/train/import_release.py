"""Turn a released stage-0 model.pt into the base run directory the continual stages start from (skips base training).

  python -m star.train.import_release MODEL_PT --data RUNS_ROOT/base/data --output RUNS_ROOT/base/run [--step 1500]

Writes OUTPUT/checkpoints/step_<step>/net_bf16.pt ({"net", "step", "run"}), OUTPUT/run.json and RUNS_ROOT/base/eval_transitions.pt
(the fixed dev transitions of tasks 0-5, built on CPU exactly as the base trainer builds them). The run record holds what the
later steps check: the sha256 of the normalization the model was trained with. Give --expected-normalization-sha256 (scripts/base.sh
does) so that data built from other demos or another split is refused instead of silently paired with the released model.
"""
import argparse
import hashlib
from pathlib import Path

import torch

from star.train.base import TASK_IDS, build_eval_transitions, read_split
from star.utils import write_json


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model_pt", type=Path)
    ap.add_argument("--data", type=Path, required=True, help="star.data.base output")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--step", type=int, default=1500)
    ap.add_argument("--expected-normalization-sha256", help="refuse unless data/normalization.json has this sha256")
    ap.add_argument("--eval-transitions-per-task", type=int, default=20)
    args = ap.parse_args(argv)
    normalization = sha256(args.data / "normalization.json")
    if args.expected_normalization_sha256 and normalization != args.expected_normalization_sha256:
        raise SystemExit(f"{args.data}/normalization.json is {normalization}, not the statistics the release was trained with")
    native = sha256(args.data / "native/dataset_statistics.json")
    if native != normalization:
        raise SystemExit("native/dataset_statistics.json differs from normalization.json")
    state = torch.load(args.model_pt, map_location="cpu", weights_only=True, mmap=True)
    if any(not key.startswith("net.") for key in state):
        raise SystemExit("not an evaluator-format model.pt (every key starts with 'net.')")
    run = {"status": "complete", "imported_from": str(args.model_pt.resolve()), "imported_sha256": sha256(args.model_pt),
           "normalization_sha256": normalization, "native_statistics_sha256": native, "steps_completed": args.step,
           "note": "released stage-0 model imported by star.train.import_release; not trained in this run directory"}
    destination = args.output / "checkpoints" / f"step_{args.step:06d}"
    destination.mkdir(parents=True, exist_ok=True)
    torch.save({"net": {key[len("net."):]: value for key, value in state.items()}, "step": args.step, "run": run},
               destination / "net_bf16.pt")
    write_json(args.output / "run.json", run)
    eval_cache = args.output.parent / "eval_transitions.pt"
    payload = build_eval_transitions(eval_cache, read_split(args.data), TASK_IDS, args.eval_transitions_per_task, args.data / "native")
    print(f"imported {args.model_pt} -> {destination / 'net_bf16.pt'}; {len(payload['samples'])} dev transitions in {eval_cache}")


if __name__ == "__main__":
    main()
