"""LIBERO-Goal (libero_goal) tasks 0-9: instructions, phase texts and the base / stage split.

Tasks 0-5 form the base stage; stages 1-4 learn tasks 6-9 in LIBERO's own order. Every task has five phases. All tasks share one
kitchen scene, so the texts name the task's own object and destination.

The texts are the ones the Goal runs trained and labelled with, copied unchanged from the research code:
  tasks 0-4  training texts of anchor_generation/data.py, judge texts judge_phases_v2 of qwen_phase_judge.py (the v3 few-shot judge,
             user-approved 2026-09-25);
  tasks 5-9  goal_tasks_5_9.py (user-approved 2026-09-25); task 7 is defined around burner ignition (v2): phases 3/4 are the first and
             second half of the knob travel before ignition (burner dark), phase 5 is lit.
TEXTS_SHA256 is pinned in tests/test_suites.py. The phase labels built on them are judge outputs, not ground truth.
"""

import hashlib
import json

SUITE = "libero_goal"
NAME = "LIBERO-Goal"
EPISODE_PREFIX = "goal"
SHORT = "Goal"
PROMPT_FUNCTION = "star.suites.libero_goal.phase_prompt"   # recorded in the data manifests
TEXTS_SHA256 = "873327f23077b7697bd2d3b3723c7b60eed045e7dd979121f6c2432554297b14"   # texts of the Goal runs (see above)
K = 5

TASKS = {
    0: "open the middle drawer of the cabinet",
    1: "put the bowl on the stove",
    2: "put the wine bottle on top of the cabinet",
    3: "open the top drawer and put the bowl inside",
    4: "put the bowl on top of the cabinet",
    5: "push the plate to the front of the stove",
    6: "put the cream cheese in the bowl",
    7: "turn on the stove",
    8: "put the bowl on the plate",
    9: "put the wine bottle on the rack",
}
BASE_TASKS = (0, 1, 2, 3, 4, 5)
STAGE_TASKS = (6, 7, 8, 9)

# pick-and-place tasks: (object, final position phrase, destination)
PICK_PLACE = {1: ("bowl", "on the stove", "stove"),
              2: ("wine bottle", "on the top of the cabinet", "top of the cabinet"),
              4: ("bowl", "on the top of the cabinet", "top of the cabinet"),
              6: ("cream cheese", "in the bowl", "bowl"),
              8: ("bowl", "on the plate", "plate"),
              9: ("wine bottle", "on the wine rack", "wine rack")}


def _check(task_id, phase_id=None):
    if task_id not in TASKS:
        raise ValueError("Expected canonical LIBERO-Goal task 0..9")
    if phase_id is not None and phase_id not in range(1, K + 1):
        raise ValueError(f"Expected phase 1..{K}")


def num_phases(task_id):
    _check(task_id)
    return K


def phases(task_id):
    return range(1, num_phases(task_id) + 1)


def cells(task_ids):
    return {(int(t), p) for t in task_ids for p in phases(t)}


def hdf5_name(task_id):
    """Cosmos-Policy-LIBERO demo file of a task: success_only/libero_goal_regen/<LIBERO task name>_demo.hdf5."""
    _check(task_id)
    return TASKS[task_id].replace(" ", "_") + "_demo.hdf5"


def phase_descriptions(task_id):
    """Training-prompt phase texts."""
    _check(task_id)
    if task_id == 0:
        return ("The gripper is approaching the middle drawer handle.",
                "The gripper is close to or contacting the middle drawer handle.",
                "The gripper has begun pulling the middle drawer outward.",
                "The middle drawer is being pulled farther open.",
                "The middle drawer is near its demonstrated open position.")
    if task_id == 3:
        return ("The gripper is approaching the top drawer handle.",
                "The gripper is opening the top drawer.",
                "The top drawer is open and the gripper is approaching, grasping, or lifting the bowl.",
                "The gripper is carrying the bowl toward the open top drawer.",
                "The bowl is approaching or entering its final position inside the top drawer.")
    if task_id == 5:
        return ("The gripper is approaching the plate at its initial position.",
                "The gripper is close to or beginning to contact the plate.",
                "The gripper has begun pushing the plate from its initial position.",
                "The gripper is pushing the plate toward the front of the stove.",
                "The plate is approaching or reaching its final position in front of the stove.")
    if task_id == 7:
        return ("The gripper is approaching the stove knob.",
                "The gripper is close to or contacting the stove knob.",
                "The gripper has begun turning the stove knob; the burner is still off.",
                "The gripper has turned the stove knob most of the way; the burner is about to turn on.",
                "The stove is on and the burner is glowing red.")
    obj, final, dest = PICK_PLACE[task_id]
    return (f"The gripper is approaching the {obj} at its initial position.",
            f"The gripper is close to or beginning to contact the {obj}.",
            f"The gripper is grasping and beginning to lift the {obj}.",
            f"The gripper is carrying the {obj} toward the {dest}.",
            f"The {obj} is approaching or entering its final position {final}.")


def phase_prompt(task_id, phase_id):
    _check(task_id, phase_id)
    return (f"Task: {TASKS[task_id]}. Progress phase {phase_id} of {K}: "
            f"{phase_descriptions(task_id)[phase_id - 1]} Generate a synchronized robot observation.")


def judge_phases(task_id):
    """Judge-only texts: what a person sees in the agent-view and wrist images."""
    _check(task_id)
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
    if task_id == 5:
        return ("The gripper is moving toward the plate but is still far from it; the plate is untouched at its starting position.",
                "The gripper is close to the plate (next to or touching its rim), but the plate has not moved.",
                "The gripper is pushing the plate, which has just started to slide from its starting position.",
                "The plate is being pushed and is clearly away from its start, but still closer to its start than to the front of the stove.",
                "The plate is near or at its final position in front of the stove.")
    if task_id == 7:
        # Phases 3 and 4 differ mainly in the wrist view: the camera turns with the gripper, so the stove edge tilts.
        return ("The gripper is moving toward the stove but is still far from the stove knob; the burner is off (dark).",
                "The gripper is near or touching the stove knob; the knob has not turned yet (the stove edge looks level in "
                "the wrist view) and the burner is off (dark).",
                "The gripper has started turning the stove knob: in the wrist view the stove edge is only slightly tilted; "
                "the burner is off (dark).",
                "The stove knob has turned more than halfway toward on: in the wrist view the stove edge is clearly tilted "
                "diagonally because the gripper has rotated; the burner is still off (dark).",
                "The burner is on: it glows red in the third-person view (the gripper may still be on the knob).")
    obj, final, dest = PICK_PLACE[task_id]
    return (f"The gripper is moving toward the {obj} but is still far from it; the {obj} is untouched at its starting position.",
            f"The gripper is close to the {obj} (above or next to it, possibly touching it), but the {obj} has not moved from its starting position.",
            f"The gripper is grasping the {obj}, which has just been lifted or moved slightly from its starting position.",
            f"The gripper is carrying the {obj}; it is clearly away from its starting position but still closer to its start than to the {dest}.",
            f"The {obj} is near, above, or {final} (its final position).")


def texts_sha256():
    """Hash of every task description and phase text, to freeze them."""
    payload = {str(i): dict(task=TASKS[i], num_phases=K, phases=phase_descriptions(i), judge=judge_phases(i),
                            prompts=[phase_prompt(i, p) for p in range(1, K + 1)]) for i in TASKS}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()
