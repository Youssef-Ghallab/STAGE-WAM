"""T5-11B embeddings of a prompt list (one GPU).

With --reuse, prompts already in another verified cache are copied and one of them is recomputed as the encoder check; without it,
--reference-pkl / --reference-prompt (the LIBERO T5 pickle) provide the check. The record (text_embeddings_record.json) certifies the
output's sha256; the trainers refuse an uncertified cache.

  python -m star.data.embeddings --prompts prompts.json [--reuse OLD.pt | --reference-pkl t5_embeddings.pkl --reference-prompt TEXT] --output OUT.pt
"""

import argparse
import gc
import json
import time
from pathlib import Path

import torch

from star.model.batches import sha256, write_json


def compare(recomputed, cached):
    a, b = recomputed.float().flatten(), cached.float().flatten()
    diff = (a - b).abs()
    cosine = float(torch.nn.functional.cosine_similarity(a[None], b[None])[0])
    result = {"identical": bool(torch.equal(recomputed, cached)), "max_abs_diff": float(diff.max()),
              "mean_abs_diff": float(diff.mean()), "max_abs_value": float(b.abs().max()), "cosine": cosine,
              "shape": list(cached.shape), "dtype": str(cached.dtype)}
    within = result["identical"] or (recomputed.shape == cached.shape and recomputed.dtype == cached.dtype and
                                     cosine >= 0.9999 and result["max_abs_diff"] <= 0.02 * result["max_abs_value"])
    result["match_kind"] = "identical" if result["identical"] else "within_bf16_tolerance" if within else "mismatch"
    result["tolerance"] = "cosine >= 0.9999 and max |diff| <= 2% of max |cached|, same shape/dtype"
    return result

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--reuse", type=Path, help="cache whose byte-identical prompts are reused (Goal); omit when nothing can be reused (Object)")
    parser.add_argument("--reference-pkl", type=Path, help="without --reuse: a {prompt: tensor} pickle (the evaluator's t5_embeddings.pkl) holding --reference-prompt, "
                        "which is recomputed and must match it (exact or within bf16 tolerance)")
    parser.add_argument("--reference-prompt", help="plain prompt of --reference-pkl to recompute as the encoder check")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prompts = [p["prompt"] for p in json.loads(args.prompts.read_text())]
    record_path = args.output.with_name("text_embeddings_record.json")
    if args.output.exists() and record_path.exists():
        record = json.loads(record_path.read_text())
        cached = torch.load(args.output, map_location="cpu", weights_only=True)
        if record.get("status") == "verified" and record.get("output_sha256") == sha256(args.output) and \
                set(cached["embeddings"]) == set(prompts):
            print(f"[text] verified cache already present: {args.output}", flush=True)
            return
        raise FileExistsError(f"{args.output} exists but is not a verified cache for these prompts; move it aside")
    if args.reuse:
        old = torch.load(args.reuse, map_location="cpu", weights_only=True)
        if old["encoder"] != "google-t5/t5-11b":
            raise ValueError("Reuse cache is not T5-11B")
        reused = [p for p in prompts if p in old["embeddings"]]
        computed = [p for p in prompts if p not in old["embeddings"]]
        check, reference = sorted(reused)[0], None
    else:
        if not (args.reference_pkl and args.reference_prompt):
            raise ValueError("Without --reuse give --reference-pkl and --reference-prompt (the encoder check)")
        import pickle
        with open(args.reference_pkl, "rb") as handle:
            reference_cache = pickle.load(handle)
        old = {"embeddings": {args.reference_prompt: reference_cache[args.reference_prompt]}}
        reused, computed = [], list(prompts)
        check = args.reference_prompt
        if check in computed:
            computed.remove(check)
            reused = [check]
    from cosmos_policy._src.predict2.inference import get_t5_emb

    started = time.monotonic()
    embeddings, fresh = {}, {}
    try:
        for index, prompt in enumerate(computed + [check]):
            fresh[prompt] = get_t5_emb.get_text_embedding(prompt).to(dtype=torch.bfloat16).cpu()
            print(f"[text] {index + 1}/{len(computed) + 1}", flush=True)
    finally:
        get_t5_emb.cosmos_encoder = None
        gc.collect()
        torch.cuda.empty_cache()
    verification = {"prompt": check, **compare(fresh[check], old["embeddings"][check])}
    for prompt in prompts:
        embeddings[prompt] = old["embeddings"][prompt] if prompt in old["embeddings"] else fresh[prompt]
        if tuple(embeddings[prompt].shape) != (1, 512, 1024) or embeddings[prompt].dtype != torch.bfloat16:
            raise ValueError(f"Unexpected embedding {tuple(embeddings[prompt].shape)} {embeddings[prompt].dtype}")
    status = "verified" if verification["match_kind"] != "mismatch" else "failed_verification"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if status == "verified":
        torch.save({"encoder": "google-t5/t5-11b", "embeddings": embeddings}, args.output.with_suffix(".tmp"))
        args.output.with_suffix(".tmp").replace(args.output)
    write_json(record_path, {
        "status": status, "encoder": "google-t5/t5-11b", "procedure": "get_t5_emb.get_text_embedding -> bf16 (train.prepare_text)",
        "prompts": len(prompts), "reused": reused, "computed": computed,
        "reuse_source": str((args.reuse or args.reference_pkl).resolve()), "reuse_source_sha256": sha256(args.reuse or args.reference_pkl),
        "reuse_mode": "reuse" if args.reuse else "encoder check against the evaluator's cached embedding of one plain task prompt",
        "prompts_file": str(args.prompts.resolve()), "prompts_sha256": sha256(args.prompts),
        "verification": verification, "seconds": round(time.monotonic() - started, 1),
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "output": str(args.output.resolve()), "output_sha256": sha256(args.output) if status == "verified" else None})
    print(json.dumps({"status": status, "verification": verification}, indent=1), flush=True)
    if status != "verified":
        raise SystemExit("Recomputed embedding does not match the cached one")

if __name__ == "__main__":
    main()
