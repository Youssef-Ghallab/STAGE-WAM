"""LIBERO-Long (libero_10) tasks 0-9: instructions, per-task phase texts, and the base / stage split.

Tasks 0-5 form the base stage; stages 1-4 learn tasks 6-9 in LIBERO's own order. Each task has K = num_phases(task) semantic phases at
its natural sub-steps (8 for the two-object tasks 0, 1, 4, 6, 7, 8; 6 for the others). Every phase text names its object and
destination in the fixed order of the demonstrations and what is already done, so tasks sharing a scene never share a sentence.
Facts behind the texts (from the HDF5 states): the object order is the same in every demonstration of a task; task 3 starts with the
bottom drawer open, task 9 with the microwave open, task 8 with the burner lit; task 6 lifts the pudding only 3-6 cm.

The texts are frozen (texts_sha256() is pinned in tests/test_tasks.py): they are the training prompts, the judge's phase definitions
and the few-shot selection's key. The phase labels built on them are judge outputs, not ground truth.
"""

import hashlib
import json

SUITE = "libero_10"          # LIBERO-Long; the LIBERO suite name used by the cosmos_policy instruction tables
NAME = "LIBERO-Long"
EPISODE_PREFIX = "long"      # episodes are named long_<task>/<demo>, frames long_<task>_<demo>_frame_<n>
SHORT = "Long"
PROMPT_FUNCTION = "long_tasks.phase_prompt"   # recorded in the data manifests
TEXTS_SHA256 = "accc9f99962fc2aa4c78f71a5849950fa8c58c572acdfd4174839a261d807f3d"   # user approval 2026-10-14

TASKS = {
    0: "put both the alphabet soup and the tomato sauce in the basket",
    1: "put both the cream cheese box and the butter in the basket",
    2: "turn on the stove and put the moka pot on it",
    3: "put the black bowl in the bottom drawer of the cabinet and close it",
    4: "put the white mug on the left plate and put the yellow and white mug on the right plate",
    5: "pick up the book and place it in the back compartment of the caddy",
    6: "put the white mug on the plate and put the chocolate pudding to the right of the plate",
    7: "put both the alphabet soup and the cream cheese box in the basket",
    8: "put both moka pots on the stove",
    9: "put the yellow and white mug in the microwave and close it",
}

SCENES = {0: "LIVING_ROOM_SCENE2", 1: "LIVING_ROOM_SCENE2", 2: "KITCHEN_SCENE3", 3: "KITCHEN_SCENE4", 4: "LIVING_ROOM_SCENE5",
          5: "STUDY_SCENE1", 6: "LIVING_ROOM_SCENE6", 7: "LIVING_ROOM_SCENE1", 8: "KITCHEN_SCENE8", 9: "KITCHEN_SCENE6"}

BASE_TASKS = (0, 1, 2, 3, 4, 5)

STAGE_TASKS = (6, 7, 8, 9)

TWO_OBJECTS = {
    0: ("alphabet soup", "tomato sauce", "in the basket", "in the basket", "lifting",
        "Both the alphabet soup and the tomato sauce are in the basket."),
    1: ("cream cheese box", "butter", "in the basket", "in the basket", "lifting",
        "Both the cream cheese box and the butter are in the basket."),
    4: ("white mug", "yellow and white mug", "on the left plate", "on the right plate", "lifting",
        "The white mug is on the left plate and the yellow and white mug is on the right plate."),
    6: ("white mug", "chocolate pudding", "on the plate", "to the right of the plate", "slightly lifting",
        "The white mug is on the plate and the chocolate pudding is to the right of the plate."),
    7: ("alphabet soup", "cream cheese box", "in the basket", "in the basket", "lifting",
        "Both the alphabet soup and the cream cheese box are in the basket."),
    8: ("moka pot nearer the stove", "other moka pot", "on the stove", "on the stove", "lifting",
        "Both moka pots are on the lit stove."),
}

_TOWARD = {"in the basket": "toward the basket", "on the left plate": "toward the left plate", "on the right plate": "toward the right plate",
           "on the plate": "toward the plate", "to the right of the plate": "toward the spot to the right of the plate",
           "on the stove": "toward the stove"}

_ONTO = {"in the basket": "into the basket", "on the left plate": "onto the left plate", "on the right plate": "onto the right plate",
         "on the plate": "onto the plate", "to the right of the plate": "down to the right of the plate", "on the stove": "onto the stove"}

PLACE_AND_CLOSE = {
    3: ("black bowl", "on the table", "the bottom drawer of the cabinet", "the bottom drawer"),
    9: ("yellow and white mug", "on the table", "the microwave", "the microwave door"),
}

def num_phases(task_id):
    """Number of semantic bins K of a task (phases are 1..K)."""
    if task_id not in TASKS:
        raise ValueError("Expected canonical LIBERO-Long task 0..9")
    return 8 if task_id in TWO_OBJECTS else 6

def hdf5_name(task_id):
    """Cosmos-Policy-LIBERO demo file of a task: success_only/libero_10_regen/<LIBERO task name>_demo.hdf5 (name = scene + language)."""
    _check(task_id)
    return f"{SCENES[task_id]}_{TASKS[task_id].replace(' ', '_')}_demo.hdf5"

def _check(task_id, phase_id=None):
    k = num_phases(task_id)
    if phase_id is not None and phase_id not in range(1, k + 1):
        raise ValueError(f"Expected phase 1..{k} for LIBERO-Long task {task_id}")

def _two_objects_training(task_id):
    a, b, goal_a, goal_b, lift_b, final = TWO_OBJECTS[task_id]
    pending = f"the {b} is still at its starting position"
    done = f"the {a} is already {goal_a}"
    return (f"The gripper is approaching the {a}; the {a} and the {b} are both at their starting positions.",
            f"The gripper is grasping and lifting the {a}; {pending}.",
            f"The gripper is carrying the {a} {_TOWARD[goal_a]}; {pending}.",
            f"The gripper is lowering the {a} {_ONTO[goal_a]} and releasing it; {pending}.",
            f"The {a} is {goal_a} and the gripper is approaching the {b}.",
            f"The gripper is grasping and {lift_b} the {b}; {done}.",
            f"The gripper is carrying the {b} {_TOWARD[goal_b]}; {done}.",
            f"The gripper is lowering the {b} {_ONTO[goal_b]}. {final}")

def _two_objects_judge(task_id):
    a, b, goal_a, goal_b, lift_b, _ = TWO_OBJECTS[task_id]
    return (f"The gripper is empty and moving toward the {a}; the {a} and the {b} are both at their starting positions.",
            f"The gripper is at the {a}, closing on it or lifting it just off its starting position; the {b} has not moved.",
            f"The gripper holds the {a} (the wrist view shows it between the fingers), clearly away from its starting position and "
            f"moving {_TOWARD[goal_a]}; the {b} has not moved.",
            f"The {a} is near, above, or being lowered {_ONTO[goal_a]}; the gripper still holds it or has just opened; the {b} has not moved.",
            f"The {a} is {goal_a} and the gripper is empty, moving toward the {b}, which has not moved yet.",
            f"The {a} is {goal_a}; the gripper is at the {b}, closing on it or {lift_b} it just off its starting position.",
            f"The {a} is {goal_a}; the gripper holds the {b}, clearly away from its starting position and moving {_TOWARD[goal_b]}.",
            f"The {b} is near, above, or being lowered {_ONTO[goal_b]}, or already {goal_b}; the {a} is {goal_a}.")

def phase_descriptions(task_id):
    """Training-prompt phase texts, K = num_phases(task_id) of them."""
    _check(task_id)
    if task_id in TWO_OBJECTS:
        return _two_objects_training(task_id)
    if task_id == 2:
        return ("The gripper is approaching the stove knob; the burner is off and the moka pot stands beside the stove.",
                "The gripper is turning the stove knob, but the burner is not glowing red yet.",
                "The burner is on and glowing red; the gripper is approaching the moka pot.",
                "The gripper is grasping and lifting the moka pot beside the lit stove.",
                "The gripper is carrying the moka pot toward the red burner.",
                "The gripper is lowering the moka pot onto the red burner. The stove is on and the moka pot is on it.")
    if task_id in PLACE_AND_CLOSE:
        obj, start, container, part = PLACE_AND_CLOSE[task_id]
        return (f"The gripper is approaching the {obj} {start}; {part} is open and {container} is empty.",
                f"The gripper is grasping and lifting the {obj}; {part} is open.",
                f"The gripper is carrying the {obj} toward the open {container.removeprefix('the ')}.",
                f"The gripper is placing the {obj} inside {container} and releasing it.",
                f"The {obj} is inside {container}; the gripper is moving to {part}, which is still open.",
                f"The gripper is pushing {part} closed with the {obj} inside.")
    # task 5: the book into the caddy
    return ("The gripper is approaching the book at its starting position on the table; the back compartment of the caddy is empty.",
            "The gripper is close to the book and beginning to contact it.",
            "The gripper is grasping the book and lifting it off the table.",
            "The gripper is carrying the book toward the caddy.",
            "The gripper holds the book above the back compartment of the caddy.",
            "The gripper is lowering the book into the back compartment of the caddy. The book is in the back compartment.")

def phase_prompt(task_id, phase_id):
    _check(task_id, phase_id)
    return (f"Task: {TASKS[task_id]}. Progress phase {phase_id} of {num_phases(task_id)}: "
            f"{phase_descriptions(task_id)[phase_id - 1]} Generate a synchronized robot observation.")

def judge_phases(task_id):
    """Judge-only texts, K of them: what a person sees in the agent-view and wrist images."""
    _check(task_id)
    if task_id in TWO_OBJECTS:
        return _two_objects_judge(task_id)
    if task_id == 2:
        return ("The gripper is empty and moving toward the stove knob; the burner is dark (the stove is off) and the moka pot has not moved.",
                "The gripper is at the stove knob, turning it; the burner is still dark (not glowing red yet) and the moka pot has not moved.",
                "The burner glows red; the gripper is empty, has left the knob and is moving toward the moka pot, which has not moved yet.",
                "The burner glows red; the gripper is at the moka pot, closing on it or lifting it just off its starting position.",
                "The burner glows red; the gripper holds the moka pot, clearly away from its starting position and moving toward the burner.",
                "The moka pot is above, being lowered onto, or standing on the red burner.")
    if task_id in PLACE_AND_CLOSE:
        obj, start, container, part = PLACE_AND_CLOSE[task_id]
        return (f"The gripper is empty and moving toward the {obj}, which is {start} at its starting position; {part} is open and "
                f"{container} is empty.",
                f"The gripper is at the {obj}, closing on it or lifting it just off its starting position; {part} is open.",
                f"The gripper holds the {obj}, clearly away from its starting position and moving toward the open "
                f"{container.removeprefix('the ')}.",
                f"The {obj} is at, above, or inside {container}; the gripper still holds it or has just released it.",
                f"The {obj} sits inside {container}; {part} is still open and the empty gripper is moving to it.",
                f"The gripper is pushing {part} shut; it is partly or fully closed with the {obj} inside.")
    return ("The gripper is empty and moving toward the book but is still far from it; the book is untouched at its starting position.",
            "The gripper is close to the book (above or next to it, possibly touching it), but the book has not moved.",
            "The gripper grasps the book, which has just been lifted or moved slightly from its starting position.",
            "The gripper holds the book, clearly away from its starting position but not yet above the caddy.",
            "The gripper holds the book just above the caddy, over or next to its back compartment.",
            "The book is being lowered into, or stands in, the back compartment of the caddy.")

def texts_sha256():
    """Hash of every task description and phase text, to freeze them (written next to the user's approval)."""
    payload = {str(i): dict(task=TASKS[i], num_phases=num_phases(i), phases=phase_descriptions(i), judge=judge_phases(i),
                            prompts=[phase_prompt(i, p) for p in range(1, num_phases(i) + 1)]) for i in TASKS}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()




def phases(task_id):
    return range(1, num_phases(task_id) + 1)


def cells(task_ids):
    return {(int(t), p) for t in task_ids for p in phases(t)}
