"""LIBERO-Object (libero_object) tasks 0-9: instructions, phase texts and the base / stage split.

Tasks 0-5 form the base stage; stages 1-4 learn tasks 6-9 in LIBERO's own order. All ten tasks are one template, "pick up the X and
place it in the basket", with five phases each (approach, contact, grasp and lift, carry, place).

The texts are frozen (user approval 2026-10-12; TEXTS_SHA256, pinned in tests/test_suites.py). texts_sha256() keeps the payload of the
approved version (it does not include num_phases). The phase labels built on them are judge outputs, not ground truth.
"""

import hashlib
import json

OBJECTS = {
    0: "alphabet soup",
    1: "cream cheese",
    2: "salad dressing",
    3: "bbq sauce",
    4: "ketchup",
    5: "tomato sauce",
    6: "butter",
    7: "milk",
    8: "chocolate pudding",
    9: "orange juice",
}
SUITE = "libero_object"
NAME = "LIBERO-Object"
EPISODE_PREFIX = "object"
SHORT = "Object"
PROMPT_FUNCTION = "star.suites.libero_object.phase_prompt"   # recorded in the data manifests
TEXTS_SHA256 = "49dec02d655f8b4c5edec99920d1c2aa99ac58ce37a34a8299b7302139f9c319"   # user approval 2026-10-12
K = 5

TASKS = {i: f"pick up the {name} and place it in the basket" for i, name in OBJECTS.items()}
BASE_TASKS = (0, 1, 2, 3, 4, 5)
STAGE_TASKS = (6, 7, 8, 9)
DESTINATION = "the basket"
FINAL = "in the basket"


def hdf5_name(task_id):
    """Cosmos-Policy-LIBERO demo file of a task: success_only/libero_object_regen/<LIBERO task name>_demo.hdf5."""
    return TASKS[task_id].replace(" ", "_") + "_demo.hdf5"


def _check(task_id, phase_id=None):
    if task_id not in TASKS:
        raise ValueError("Expected canonical LIBERO-Object task 0..9")
    if phase_id is not None and phase_id not in range(1, 6):
        raise ValueError("Expected phase 1..5")


def phase_descriptions(task_id):
    """Training-prompt phase texts (the style of goal_tasks_5_9.phase_descriptions)."""
    _check(task_id)
    obj = OBJECTS[task_id]
    return (f"The gripper is approaching the {obj} at its initial position.",
            f"The gripper is close to or beginning to contact the {obj}.",
            f"The gripper is grasping and beginning to lift the {obj}.",
            f"The gripper is carrying the {obj} toward {DESTINATION}.",
            f"The {obj} is approaching or entering its final position {FINAL}.")


def phase_prompt(task_id, phase_id):
    _check(task_id, phase_id)
    return (f"Task: {TASKS[task_id]}. Progress phase {phase_id} of 5: "
            f"{phase_descriptions(task_id)[phase_id - 1]} Generate a synchronized robot observation.")


def judge_phases(task_id):
    """Judge-only texts (the style of goal_tasks_5_9.judge_phases): what a person sees in the agent-view and wrist images."""
    _check(task_id)
    obj = OBJECTS[task_id]
    return (f"The gripper is moving toward the {obj} but is still far from it; the {obj} is untouched at its starting position.",
            f"The gripper is close to the {obj} (above or next to it, possibly touching it), but the {obj} has not moved from its starting position.",
            f"The gripper is grasping the {obj}, which has just been lifted or moved slightly from its starting position.",
            f"The gripper is carrying the {obj}; it is clearly away from its starting position but still closer to its start than to {DESTINATION}.",
            f"The {obj} is near, above, or {FINAL} (its final position).")


def texts_sha256():
    """Hash of every task description and phase text, to freeze them (written next to the user's approval)."""
    payload = {str(i): dict(task=TASKS[i], phases=phase_descriptions(i), judge=judge_phases(i),
                            prompts=[phase_prompt(i, p) for p in range(1, 6)]) for i in TASKS}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def num_phases(task_id):
    _check(task_id)
    return K


def phases(task_id):
    return range(1, num_phases(task_id) + 1)


def cells(task_ids):
    return {(int(t), p) for t in task_ids for p in phases(t)}
