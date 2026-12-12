"""Merge fixed dev-transition files (old tasks of a stage) into one file for the continual trainer.

  python -m star.data.merge_eval_transitions --inputs PART1.pt PART2.pt --output MERGED.pt
"""

import argparse
import hashlib
import json
from pathlib import Path

import torch


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()

def merge_payloads(payloads):
    """Concatenate {"episodes", "rows", "samples"} payloads; episodes must be disjoint and rows/samples aligned."""
    episodes, rows, samples, seen = [], [], [], set()
    for index, payload in enumerate(payloads):
        if set(payload) != {"episodes", "rows", "samples"} or len(payload["rows"]) != len(payload["samples"]):
            raise ValueError(f"Part {index} is not an evaluation-transition payload: keys {sorted(payload)}")
        keys = {(int(e["task_id"]), e["demo"]) for e in payload["episodes"]}
        if len(keys) != len(payload["episodes"]) or keys & seen:
            raise ValueError(f"Part {index} repeats an episode already present: {sorted(keys & seen)}")
        seen |= keys
        covered = {(int(s["meta"]["task_id"]), s["meta"]["demo"]) for s in payload["samples"]}
        if not covered <= keys:
            raise ValueError(f"Part {index} holds samples of episodes it does not list: {sorted(covered - keys)}")
        episodes += payload["episodes"]
        rows += payload["rows"]
        samples += payload["samples"]
    return {"episodes": episodes, "rows": rows, "samples": samples}

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--inputs", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")
    payloads = [torch.load(path, map_location="cpu", weights_only=False) for path in args.inputs]
    merged = merge_payloads(payloads)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp")
    torch.save(merged, temporary)
    temporary.replace(args.output)
    record = {"inputs": [{"path": str(path.resolve()), "sha256": sha256_file(path), "episodes": len(p["episodes"]),
                          "samples": len(p["samples"])} for path, p in zip(args.inputs, payloads)],
              "output": str(args.output.resolve()), "output_sha256": sha256_file(args.output),
              "episodes": [{"task_id": int(e["task_id"]), "demo": e["demo"]} for e in merged["episodes"]],
              "samples": len(merged["samples"])}
    args.output.with_suffix(".record.json").write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps({"episodes": len(merged["episodes"]), "samples": len(merged["samples"])}))

if __name__ == "__main__":
    main()
