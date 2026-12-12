"""LIBERO-Spatial (libero_spatial) tasks 0-9: instructions, phase texts and the base / stage split.

Tasks 0-5 form the base stage; stages 1-4 learn tasks 6-9 in LIBERO's own order. All ten tasks are one template, "pick up the black
bowl <where> and place it on the plate", in one layout with TWO identical black bowls, so every text says which bowl (where it starts)
and where the other bowl stays; texts of different tasks never coincide. Five phases per task. Starting places (BDDL init) of target /
other bowl: 0 between the plate and the ramekin / next to the ramekin; 1 next to the ramekin / next to the cookie box; 2 table centre /
next to the plate; 3 on the cookie box / on top of the wooden cabinet; 4 in the open top drawer of the wooden cabinet / on top of the
wooden cabinet; 5 on the ramekin / on the cookie box; 6 next to the cookie box / on the stove; 7 on the stove / on top of the wooden
cabinet; 8 next to the plate / next to the ramekin; 9 on top of the wooden cabinet / on the stove.

The texts are frozen: v1 user approval 2026-10-23; v2 2026-10-24 changed only the judge texts of phases 2 and 4 of tasks 0 and 8
(NEAR_PLATE), after the judge called "at the bowl" "carrying" when the plate is next to the bowl. TEXTS_SHA256 is v2, pinned in
tests/test_suites.py. The phase labels built on them are judge outputs, not ground truth.
"""

import hashlib
import json

PLACES = {
    0: "between the plate and the ramekin",
    1: "next to the ramekin",
    2: "from table center",
    3: "on the cookie box",
    4: "in the top drawer of the wooden cabinet",
    5: "on the ramekin",
    6: "next to the cookie box",
    7: "on the stove",
    8: "next to the plate",
    9: "on the wooden cabinet",
}
SUITE = "libero_spatial"
NAME = "LIBERO-Spatial"
EPISODE_PREFIX = "spatial"
SHORT = "Spatial"
PROMPT_FUNCTION = "star.suites.libero_spatial.phase_prompt"   # recorded in the data manifests
TEXTS_SHA256 = "027d35c707db0eec240e342007fc559fe5592245b39c9e683a06b4361544875e"   # v2, user approval 2026-10-24

TASKS = {i: f"pick up the black bowl {place} and place it on the plate" for i, place in PLACES.items()}
BASE_TASKS = (0, 1, 2, 3, 4, 5)
STAGE_TASKS = (6, 7, 8, 9)
K = 5
NEAR_PLATE = (0, 8)   # the target bowl starts next to the plate: the judge (v1) called "at the bowl" "carrying" (judge/REPORT.md)

# (where the target bowl starts, as a phrase after "the black bowl"; how it is lifted; where it was taken from; where the other bowl stays)
SCENE = {
    0: ("between the plate and the ramekin", "off the table", "from between the plate and the ramekin", "next to the ramekin"),
    1: ("next to the ramekin", "off the table", "from next to the ramekin", "next to the cookie box"),
    2: ("in the center of the table", "off the table", "from the center of the table", "next to the plate"),
    3: ("on top of the cookie box", "off the cookie box", "from the cookie box", "on top of the wooden cabinet"),
    4: ("inside the open top drawer of the wooden cabinet", "out of the open drawer", "out of the top drawer", "on top of the wooden cabinet"),
    5: ("on top of the ramekin", "off the ramekin", "from the ramekin", "on the cookie box"),
    6: ("next to the cookie box", "off the table", "from next to the cookie box", "on the stove"),
    7: ("on the stove", "off the stove", "from the stove", "on top of the wooden cabinet"),
    8: ("next to the plate", "off the table", "from next to the plate", "next to the ramekin"),
    9: ("on top of the wooden cabinet", "off the cabinet top", "from the top of the wooden cabinet", "on the stove"),
}


def num_phases(task_id):
    _check(task_id)
    return K


def hdf5_name(task_id):
    """Cosmos-Policy-LIBERO demo file of a task: success_only/libero_spatial_regen/<LIBERO task name>_demo.hdf5."""
    _check(task_id)
    return TASKS[task_id].replace(" ", "_") + "_demo.hdf5"


def _check(task_id, phase_id=None):
    if task_id not in TASKS:
        raise ValueError("Expected canonical LIBERO-Spatial task 0..9")
    if phase_id is not None and phase_id not in range(1, K + 1):
        raise ValueError(f"Expected phase 1..{K}")


def phase_descriptions(task_id):
    """Training-prompt phase texts (the style of object_tasks.phase_descriptions, discriminative as long_tasks)."""
    _check(task_id)
    start, lift, taken, other = SCENE[task_id]
    return (f"The gripper is approaching the black bowl {start}; the other black bowl stays {other}.",
            f"The gripper is close to the black bowl {start} and closing on its rim; the bowl has not moved yet.",
            f"The gripper is grasping the black bowl {start} and lifting it {lift}.",
            f"The gripper is carrying the black bowl {taken} toward the plate; the other black bowl stays {other}.",
            f"The gripper is lowering the black bowl {taken} onto the plate. The black bowl is on the plate.")


def phase_prompt(task_id, phase_id):
    _check(task_id, phase_id)
    return (f"Task: {TASKS[task_id]}. Progress phase {phase_id} of {K}: "
            f"{phase_descriptions(task_id)[phase_id - 1]} Generate a synchronized robot observation.")


def judge_phases(task_id):
    """Judge-only texts (the style of object_tasks.judge_phases): what a person sees in the agent-view and wrist images."""
    _check(task_id)
    start, lift, taken, other = SCENE[task_id]
    if task_id in NEAR_PLATE:   # v2 (2026-10-24): phases 2 and 4 say what tells "at the bowl" from "carrying" when the plate is next to it
        at_bowl = (f"The gripper is at the black bowl {start} (above it or around its rim, possibly closing on it); the bowl still "
                   f"rests on the table at its starting position, right next to the plate, so the plate already appears beside it, "
                   f"in the wrist view too.")
        carrying = (f"The black bowl {taken} has been lifted off the table: the closed gripper holds it in the air, clearly above "
                    f"the table, and moves it toward the plate, not yet above the plate; the other black bowl is still {other}.")
    else:
        at_bowl = (f"The gripper is at the black bowl {start} (above it or around its rim, possibly closing on it), but the bowl has "
                   f"not moved from its starting position.")
        carrying = (f"The gripper holds the black bowl {taken}, clearly away from where it started, and moves it toward the plate, "
                    f"not yet above the plate; the other black bowl is still {other}.")
    return (f"The gripper is empty and moving toward the black bowl {start}, still far from it; both black bowls are at their "
            f"starting positions (the other one {other}).",
            at_bowl,
            f"The gripper holds the black bowl that was {start}, which has just been lifted {lift}; it is still close to its "
            f"starting position.",
            carrying,
            f"The black bowl {taken} is above, being lowered onto, or resting on the plate; the gripper still holds it or has "
            f"opened; the other black bowl is still {other}.")


def task_texts_sha256(task_id):
    """Hash of one task's description and texts: labels of a task stay valid across versions while this hash is unchanged."""
    _check(task_id)
    return hashlib.sha256(json.dumps(dict(task=TASKS[task_id], num_phases=K, phases=phase_descriptions(task_id),
                                          judge=judge_phases(task_id), prompts=[phase_prompt(task_id, p) for p in range(1, K + 1)]),
                                     sort_keys=True).encode()).hexdigest()


def texts_sha256():
    """Hash of every task description and phase text, to freeze them (written next to the user's approval)."""
    payload = {str(i): dict(task=TASKS[i], num_phases=K, phases=phase_descriptions(i), judge=judge_phases(i),
                            prompts=[phase_prompt(i, p) for p in range(1, K + 1)]) for i in TASKS}
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def phases(task_id):
    return range(1, num_phases(task_id) + 1)


def cells(task_ids):
    return {(int(t), p) for t in task_ids for p in phases(t)}
