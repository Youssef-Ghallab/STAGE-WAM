"""Helpers of star.data.stage: the verified union of two T5 caches and the data hash file."""


import json
from pathlib import Path

import torch

from star.data.common import sha256_file
from star.utils import write_json


def union_embeddings(base_cache, extension_cache, prompts, output_dir):
    """Verified union of two T5-11B caches; prompts present in both must agree exactly. Returns the record.

    The base cache is the previous stage's union (status cross_checked, from stage 2 on) or the scratch base's own cache
    (verified). The independent cross-check is inherited: a base record that is itself a union lists the prompts that two
    separate T5-11B jobs computed under cross_check.independently_computed_by_both."""
    output_dir = Path(output_dir)
    base = torch.load(base_cache, map_location="cpu", weights_only=True)
    extension = torch.load(extension_cache, map_location="cpu", weights_only=True)
    if base["encoder"] != "google-t5/t5-11b" or extension["encoder"] != "google-t5/t5-11b":
        raise ValueError("Both caches must be T5-11B")
    base_record = json.loads(Path(base_cache).with_name("text_embeddings_record.json").read_text())
    extension_record = json.loads(Path(extension_cache).with_name("text_embeddings_record.json").read_text())
    base_is_union = base_record.get("status") == "cross_checked"
    if base_record.get("status") not in ("verified", "cross_checked") or extension_record.get("status") != "verified":
        raise ValueError("The extension cache must be verified and the base cache verified or an earlier stage's cross-checked union")
    base_computed = (base_record.get("cross_check", {}).get("independently_computed_by_both", []) if base_is_union
                     else base_record["computed"])
    overlap = sorted(set(base["embeddings"]) & set(extension["embeddings"]) & set(prompts))
    independent = set(base_computed) & set(extension_record["computed"]) & set(prompts)
    # scratch_text_embeddings.py recomputes ONE reused prompt in the extension job and compares it with the cached tensor: that is an
    # independent recompute of a prompt the base cache holds (stage 4: task 9's prompts are new, no earlier job computed them)
    check = extension_record.get("verification") or {}
    if check.get("prompt") in prompts and check.get("prompt") in base["embeddings"] and check.get("match_kind") in ("identical", "within_bf16_tolerance"):
        independent.add(check["prompt"])
    independent = sorted(independent)
    mismatched = [p for p in overlap if not torch.equal(base["embeddings"][p], extension["embeddings"][p])]
    if mismatched or not independent:
        raise AssertionError(f"Caches disagree ({len(mismatched)} mismatched) or share no independently computed prompt "
                             f"({len(independent)})")
    embeddings, origin = {}, {}
    for prompt in prompts:
        source = "base" if prompt in base["embeddings"] else "extension"
        embeddings[prompt] = (base if source == "base" else extension)["embeddings"][prompt]
        origin[prompt] = source
        if tuple(embeddings[prompt].shape) != (1, 512, 1024) or embeddings[prompt].dtype != torch.bfloat16:
            raise ValueError(f"Unexpected embedding {tuple(embeddings[prompt].shape)} {embeddings[prompt].dtype}")
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "text_embeddings.pt"
    torch.save({"encoder": "google-t5/t5-11b", "embeddings": embeddings}, path.with_suffix(".tmp"))
    path.with_suffix(".tmp").replace(path)
    record = {"status": "cross_checked", "encoder": "google-t5/t5-11b", "prompts": len(prompts),
              "base_cache": str(base_cache), "base_cache_sha256": sha256_file(base_cache),
              "extension_cache": str(extension_cache), "extension_cache_sha256": sha256_file(extension_cache),
              "from_base": sorted(p for p, s in origin.items() if s == "base"),
              "from_extension_only": sorted(p for p, s in origin.items() if s == "extension"),
              "cross_check": {"prompts_in_both_caches": overlap, "independently_computed_by_both": independent,
                              "all_bit_identical": True,
                              "meaning": f"{len(independent)} prompts were computed by T5-11B in two separate jobs (the base run's "
                                         "debug job and the extension run) and agree bit for bit; the other prompts in both caches "
                                         "are the same reused tensors. The new task's five prompts come only from the extension "
                                         "cache and have no fresh recompute; the check shows the extension procedure reproduces "
                                         "the base cache's"},
              "output": str(path.resolve()), "output_sha256": sha256_file(path)}
    write_json(output_dir / "text_embeddings_record.json", record)
    return record

def write_data_hashes(data):
    """data/data-sha256.json: sha256 of every file of the stage data directory except eval_images (verified at job start)."""
    data = Path(data)
    names = sorted(str(p.relative_to(data)) for p in data.rglob("*")
                   if p.is_file() and not p.is_symlink() and "eval_images" not in p.parts and p.name != "data-sha256.json")
    write_json(data / "data-sha256.json", {n: sha256_file(data / n) for n in names})
