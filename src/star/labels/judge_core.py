"""Qwen3.8-27B phase judge: prompt construction, answers and the few-shot store shared by star.labels.judge_long."""


import hashlib
import json
from pathlib import Path

ANSWERS = ["0", "1", "2", "3", "4", "5"]

def sha256_bytes(content):
    return hashlib.sha256(content).hexdigest()

_FEWSHOT = {}  # task -> phase -> reference record; filled by load_fewshot() for v3_fewshot

def judge_phases_v2(task_id):
    """Judge-only descriptions (not the training prompts), written to match the offline geometry bins:
    pick-place 0-20/20-40 = far/near approach with the object unmoved, 40-60 = moved < 3.5 cm,
    60-80/80-100 = first/second half of the carry toward the final position; drawers follow opening extent."""
    if task_id == 0:
        return ("The gripper is moving toward the cabinet but is still far from the middle drawer handle; the middle drawer is closed.",
                "The gripper is near or touching the middle drawer handle; the middle drawer is still closed.",
                "The middle drawer has started to open but is only slightly open (less than about one third of its full travel).",
                "The middle drawer is roughly half open.",
                "The middle drawer is mostly or fully open.")
    if task_id == 3:
        return ("The gripper is moving toward the top drawer handle; the top drawer is closed and the bowl has not been touched.",
                "The gripper is at the top drawer handle and the top drawer is partly open, being pulled open.",
                "The top drawer is open; the gripper is moving to the bowl, or has just grasped it and lifted it slightly off the table.",
                "The gripper is carrying the bowl away from its starting position; the bowl is still closer to its start than to the open drawer.",
                "The bowl is near, above, or inside the open top drawer (its final position).")
    if task_id not in (1, 2, 4):
        raise ValueError(f"Unexpected task {task_id}")
    obj = "wine bottle" if task_id == 2 else "bowl"
    dest = "stove" if task_id == 1 else "top of the cabinet"
    return (f"The gripper is moving toward the {obj} but is still far from it; the {obj} is untouched at its starting position.",
            f"The gripper is close to the {obj} (above or next to it, possibly touching it), but the {obj} has not moved from its starting position.",
            f"The gripper is grasping the {obj}, which has just been lifted or moved slightly from its starting position.",
            f"The gripper is carrying the {obj}; it is clearly away from its starting position but still closer to its start than to the {dest}.",
            f"The {obj} is near, above, or on the {dest} (its final position).")

def load_fewshot(path):
    """Load the user-confirmed reference selection; verify every image against its recorded hash."""
    record = json.loads(Path(path).read_text())
    if record.get("status") != "confirmed by user":
        raise ValueError(f"Few-shot selection is not user-confirmed: {record.get('status')!r}")
    _FEWSHOT.clear()
    for task, phases in record["selection"].items():
        if sorted(phases) != ["1", "2", "3", "4", "5"]:
            raise ValueError(f"Task {task} needs one reference per phase")
        for phase, ref in phases.items():
            for key in ("agent_image", "wrist_image"):
                if sha256_bytes(Path(ref[key]).read_bytes()) != record["image_sha256"][f"{task}:{phase}"][key]:
                    raise ValueError(f"Reference image changed: task {task} phase {phase} {key}")
        _FEWSHOT[int(task)] = {int(phase): ref for phase, ref in phases.items()}
    return sha256_bytes(Path(path).read_bytes())

def fewshot_parts(frame):
    """Text pieces of the v3 prompt; images go between them (5 reference pairs, then the query pair)."""
    phases = "\n".join(f"{i}. {text}" for i, text in enumerate(judge_phases_v2(frame["task_id"]), 1))
    intro = ("A robot arm performs a tabletop task in simulation.\n"
             f"Task: {frame['task_description']}.\n"
             "A successful demonstration passes through five progress phases:\n"
             f"{phases}\n"
             "Below are reference examples from other successful demonstrations of this task, one per phase. "
             "Each reference shows the third-person camera view followed by the wrist camera mounted on the gripper.")
    labels = [f"Reference for phase {phase} (third-person view, then wrist view):" for phase in range(1, 6)]
    query = "Now the moment to judge (third-person view, then wrist view):"
    question = ("Which phase does this moment show? Compare it with the references and use both views: the wrist camera "
                "shows grasp and contact, the third-person view shows where the object, drawer and destination are. "
                "Pay attention to whether the object has moved from its starting position and how far along its path it is. "
                "The references show typical examples; the scene details and robot pose can differ.\n"
                "If the moment seems to fall between phases, choose the single closest phase.\n"
                "Give your final answer as a single digit from 1 to 5.")
    return intro, labels, query, question

def fewshot_fields(frame, variant):
    if variant != "v3_fewshot":
        return {}
    refs = _FEWSHOT[frame["task_id"]]
    return {"fewshot_reference_ids": [refs[p]["sample_id"] for p in range(1, 6)],
            "query_shares_reference_episode": frame["episode"] in {refs[p]["episode"] for p in range(1, 6)},
            "query_is_reference": frame["sample_id"] in {refs[p]["sample_id"] for p in range(1, 6)}}
