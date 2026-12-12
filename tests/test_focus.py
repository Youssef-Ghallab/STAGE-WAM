"""CPU checks for the focus second stage (2026-10-17): the focus-weighted replay draw, the focus file validation and the scoring summary."""
import json
from pathlib import Path

import numpy as np
import pytest

from star.train.continual_data import focus_replay_draw, load_focus, replay_draw, sha256_file

TASK_RANGES = [(0, 6), (6, 3), (9, 3)]   # 12 items over three tasks


def test_share_zero_is_the_stage_draw():
    focus = np.ones(12)
    plain, focused = replay_draw(TASK_RANGES, 8, 0, 3), focus_replay_draw(TASK_RANGES, focus, 0.0, 8, 0, 3)
    for step in (1, 2, 50):
        for position in (0, 7, 29):
            assert focused(step, position) == plain(step, position)


def test_share_one_follows_the_focus_distribution():
    focus = np.zeros(12)
    focus[[2, 10]] = [3.0, 1.0]
    draw = focus_replay_draw(TASK_RANGES, focus, 1.0, 8, 0, 0)
    picks = [i for step in range(1, 401) for i in draw(step, 0)]
    assert set(picks) == {2, 10}
    assert abs(picks.count(2) / len(picks) - 0.75) < 0.03


def test_half_share_keeps_the_other_draws():
    focus = np.zeros(12)
    focus[11] = 1.0
    plain, focused = replay_draw(TASK_RANGES, 8, 5, 1), focus_replay_draw(TASK_RANGES, focus, 0.5, 8, 5, 1)
    changed = kept = 0
    for step in range(1, 301):
        for a, b in zip(plain(step, 3), focused(step, 3)):
            if a == b:
                kept += 1
            else:
                assert b == 11
                changed += 1
    assert 0.4 < changed / (changed + kept) < 0.55   # ~half replaced (a replaced draw can coincide with item 11)


def test_bad_focus_vectors_are_refused():
    with pytest.raises(ValueError):
        focus_replay_draw(TASK_RANGES, np.ones(11), 0.5, 8, 0, 0)
    with pytest.raises(ValueError):
        focus_replay_draw(TASK_RANGES, np.zeros(12), 0.5, 8, 0, 0)
    with pytest.raises(ValueError):
        focus_replay_draw(TASK_RANGES, np.ones(12), 1.5, 8, 0, 0)


class FakeReplay:
    def __init__(self, export_dir, items):
        self.export_dir, self.items = export_dir, items

    def __len__(self):
        return len(self.items)

    def describe(self, i):
        return self.items[i]


def test_load_focus_checks_alignment_and_export(tmp_path):
    (tmp_path / "manifest.json").write_text("{}")
    items = [{"task": t, "rollout": f"demo_{r}", "chunk": k} for t in (0, 1) for r in range(2) for k in range(3)]
    replay = FakeReplay(tmp_path, items)
    payload = {"items": items, "focus_probability": [1 / 12] * 12, "replay_manifest_sha256": sha256_file(tmp_path / "manifest.json")}
    path = tmp_path / "focus.json"
    path.write_text(json.dumps(payload))
    probs, _ = load_focus(path, replay)
    assert probs.shape == (12,)
    path.write_text(json.dumps({**payload, "items": items[::-1]}))
    with pytest.raises(ValueError, match="item 0"):
        load_focus(path, replay)
    path.write_text(json.dumps({**payload, "replay_manifest_sha256": "0" * 64}))
    with pytest.raises(ValueError, match="different replay"):
        load_focus(path, replay)
