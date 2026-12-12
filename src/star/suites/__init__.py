"""The four LIBERO suites. One module per suite with the same interface: SUITE, NAME, EPISODE_PREFIX, TEXTS_SHA256, TASKS,
BASE_TASKS, STAGE_TASKS, num_phases, phases, cells, hdf5_name, phase_descriptions, phase_prompt, judge_phases, texts_sha256."""

import importlib

SUITES = ("libero_10", "libero_goal", "libero_object", "libero_spatial")


def load(name):
    if name not in SUITES:
        raise ValueError(f"Unknown suite {name!r}; expected one of {SUITES}")
    return importlib.import_module(f"star.suites.{name}")
