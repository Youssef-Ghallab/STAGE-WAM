"""Points the judge core at the active suite (LIBERO-Long by default): the frozen phase texts, answers 0..8, a K-phase few-shot prompt (one reference pair per
phase, from the confirmed selection, every image checked against its sha256) and the vision speed fix.
"""

import json
from pathlib import Path

from star import tasks
from star.labels.judge_patch import patch_embed_as_linear

ANSWERS = [str(d) for d in range(9)]

def fewshot_parts(frame):
    """Text pieces of the v3 prompt with K = num_phases(task) phases; images go between them (K reference pairs, then the query pair)."""
    from star.labels import judge_core as q
    k = tasks.num_phases(frame["task_id"])
    phases = "\n".join(f"{i}. {text}" for i, text in enumerate(q.judge_phases_v2(frame["task_id"]), 1))
    intro = ("A robot arm performs a tabletop task in simulation.\n"
             f"Task: {frame['task_description']}.\n"
             f"A successful demonstration passes through {'five' if k == 5 else k} progress phases:\n"   # "five": the 5-phase v3 prompt of Goal / Object / Spatial
             f"{phases}\n"
             "Below are reference examples from other successful demonstrations of this task, one per phase. "
             "Each reference shows the third-person camera view followed by the wrist camera mounted on the gripper.")
    labels = [f"Reference for phase {phase} (third-person view, then wrist view):" for phase in range(1, k + 1)]
    query = "Now the moment to judge (third-person view, then wrist view):"
    question = ("Which phase does this moment show? Compare it with the references and use both views: the wrist camera "
                "shows grasp and contact, the third-person view shows where the object, drawer and destination are. "
                "Pay attention to whether the object has moved from its starting position and how far along its path it is. "
                "The references show typical examples; the scene details and robot pose can differ.\n"
                "If the moment seems to fall between phases, choose the single closest phase.\n"
                f"Give your final answer as a single digit from 1 to {k}.")
    return intro, labels, query, question

def fewshot_fields(frame, variant):
    from star.labels import judge_core as q
    if variant != "v3_fewshot":
        return {}
    refs = q._FEWSHOT[frame["task_id"]]
    phases = range(1, tasks.num_phases(frame["task_id"]) + 1)
    return {"fewshot_reference_ids": [refs[p]["sample_id"] for p in phases],
            "query_shares_reference_episode": frame["episode"] in {refs[p]["episode"] for p in phases},
            "query_is_reference": frame["sample_id"] in {refs[p]["sample_id"] for p in phases}}

def load_fewshot(path):
    """The user-confirmed selection of the suite: one reference per phase 1..K of every task, every image checked against its sha256."""
    from star.labels import judge_core as q
    record = json.loads(Path(path).read_text())
    if record.get("status") != "confirmed by user":
        raise ValueError(f"Few-shot selection is not user-confirmed: {record.get('status')!r}")
    if record.get("texts_sha256") != tasks.texts_sha256():
        raise ValueError("Few-shot selection was made for other phase texts")
    q._FEWSHOT.clear()
    for task, phases in record["selection"].items():
        k = tasks.num_phases(int(task))
        if sorted(phases, key=int) != [str(p) for p in range(1, k + 1)]:
            raise ValueError(f"Task {task} needs one reference per phase 1..{k}")
        for phase, ref in phases.items():
            for key in ("agent_image", "wrist_image"):
                if q.sha256_bytes(Path(ref[key]).read_bytes()) != record["image_sha256"][f"{task}:{phase}"][key]:
                    raise ValueError(f"Reference image changed: task {task} phase {phase} {key}")
        q._FEWSHOT[int(task)] = {int(phase): ref for phase, ref in phases.items()}
    return q.sha256_bytes(Path(path).read_bytes())

def patch_judge(strict=False):
    """Point qwen_phase_judge at the suite's texts, answers and K-phase prompt; the vision patch embedding -> matrix multiply."""
    from star.labels import judge_core as q
    q.judge_phases_v2 = tasks.judge_phases
    q.ANSWERS = ANSWERS
    q.fewshot_parts = fewshot_parts
    q.fewshot_fields = fewshot_fields
    q.load_fewshot = load_fewshot
    try:
        from transformers.models.qwen3_5 import modeling_qwen3_5
    except ImportError:
        if strict:
            raise
    else:
        modeling_qwen3_5.Qwen3_5VisionPatchEmbed.forward = patch_embed_as_linear
    return q
