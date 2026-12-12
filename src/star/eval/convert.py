"""Convert a trainer checkpoint (net_bf16.pt) into the evaluator's model.pt ({"net.<key>": tensor}), bit for bit.

With --reference-model-pt every converted key must exist in the reference (the evaluator's loader would silently skip a misnamed key).

  python -m star.eval.convert NET_BF16.pt OUT/model.pt [--reference-model-pt REF/model.pt] [--expect-step N]
"""

import argparse
import json
from pathlib import Path

import torch

from star.train.continual_data import sha256_file


def load_net_checkpoint_cpu(path):
    with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
        payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if set(payload) - {"net", "step", "run"} or "net" not in payload:
        raise ValueError(f"{path}: not a trainer net checkpoint (keys {sorted(payload)})")
    return payload

def convert_state(net_state, reference_keys=None):
    """{key: tensor} -> {'net.<key>': tensor}; with reference keys, every converted key must exist there (no silent skips)."""
    if any(k.startswith("net.") for k in net_state):
        raise ValueError("Net state already carries a net. prefix")
    converted = {f"net.{key}": value for key, value in net_state.items()}
    if reference_keys is not None:
        unknown = sorted(set(converted) - set(reference_keys))
        if unknown:
            raise ValueError(f"{len(unknown)} converted keys are absent from the reference model.pt, e.g. {unknown[:5]}")
        extra = sorted(set(reference_keys) - set(converted))
        non_te = [k for k in extra if not k.endswith("._extra_state")]
        if non_te:
            raise ValueError(f"{len(non_te)} reference keys (not TE extra state) are missing from the net, e.g. {non_te[:5]}")
    return converted

def convert(net_path, out_path, reference=None, expect_step=None):
    payload = load_net_checkpoint_cpu(net_path)
    if expect_step is not None and int(payload["step"]) != expect_step:
        raise ValueError(f"{net_path}: step {payload['step']} != expected {expect_step}")
    reference_keys = None
    if reference:
        reference_keys = set(torch.load(reference, map_location="cpu", weights_only=True, mmap=True))
    converted = convert_state(payload["net"], reference_keys)
    non_finite = [k for k, v in converted.items() if v.is_floating_point() and not torch.isfinite(v).all()]
    if non_finite:
        raise ValueError(f"Nonfinite tensors: {non_finite[:5]}")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = out_path.with_suffix(".pt.tmp")
    torch.save(converted, temporary)
    temporary.replace(out_path)
    dtypes = {}
    for value in converted.values():
        dtypes[str(value.dtype)] = dtypes.get(str(value.dtype), 0) + 1
    record = {"source": str(Path(net_path).resolve()), "source_sha256": sha256_file(net_path), "step": int(payload["step"]),
              "keys": len(converted), "dtypes": dtypes, "reference_model_pt": str(reference) if reference else None,
              "reference_keys": len(reference_keys) if reference_keys is not None else None,
              "output": str(out_path.resolve()), "output_sha256": sha256_file(out_path)}
    out_path.with_name(out_path.name + ".json").write_text(json.dumps(record, indent=2) + "\n")
    return record

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("net", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--reference-model-pt", type=Path)
    parser.add_argument("--expect-step", type=int)
    args = parser.parse_args()
    print(json.dumps(convert(args.net, args.output, args.reference_model_pt, args.expect_step), indent=1))
