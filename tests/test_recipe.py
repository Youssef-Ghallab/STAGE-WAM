"""The training recipe's deterministic pieces. Golden values were produced by the code that trained the published run (checked
equal on 2026-12-12); a change here changes the experiment."""
import numpy as np
import pytest
import torch

from star.train import common, continual, continual_data, transitions


def test_stage_schedule_is_30_microbatches_half_replay():
    mix = continual_data.parse_mix(continual_data.DEFAULT_MIX)
    schedule = continual_data.continual_schedule(mix, 30)
    assert schedule[:6] == ["anchor", "policy", "world", "distill", "rpolicy", "rworld"] and schedule == schedule[:6] * 5
    shares = continual_data.batch_shares(schedule, 8, 8)
    assert shares["current"] * 2 == shares["total"] == 1920


def test_base_schedule_is_equal_thirds():
    schedule = transitions.microbatch_schedule({"anchor": 1, "policy": 1, "world": 1}, 30)
    assert schedule == ["anchor", "policy", "world"] * 10


def test_replay_rows_carry_the_loss_mass_of_their_role():
    weights = continual.role_weights()
    assert sum(weights["rpolicy"].values()) == sum(weights["policy"].values()) == 4.0
    assert weights["rworld"] == weights["world"] == {5: 1.0, 6: 1.0, 7: 1.0}
    assert weights["distill"] == weights["anchor"] == {5: 1.0, 6: 0.5, 7: 0.5}


def test_distillation_sigmas():
    mask, values = continual.distill_sigma_plan(1, 0, 8)
    assert mask.all()
    assert np.allclose(values.numpy(), [0.052357, 0.286588, 0.042899, 14.928838, 4.425287, 17.661598, 0.631841, 3.806144], atol=1e-6)
    assert np.allclose(continual.distill_sigma_plan(201, 1, 4)[1].numpy(), [0.270979, 0.025173, 0.799815, 0.550859], atol=1e-6)
    many = torch.cat([continual.distill_sigma_plan(s, 0, 8)[1] for s in range(1, 2001)])
    assert many.min() >= 0.02 and many.max() < 80 and 0.44 < (many < 1).float().mean() < 0.50   # log-uniform: 47% below 1


def test_draws():
    ranges = [(0, 1440), (1440, 1440), (2880, 1440)]
    assert continual_data.replay_draw(ranges, 8, 0, 3)(5, 7) == [3461, 850, 243, 2843, 1137, 3773, 3861, 3811]
    focus = np.arange(4320, dtype=float)
    assert continual_data.focus_replay_draw(ranges, focus, 0.75, 8, 0, 2)(201, 4) == [4271, 3930, 2644, 2103, 2603, 2181, 779, 4164]
    assert continual_data.native_draw(10000, 8, 0, 1)(3, 2) == [7393, 8275, 7939, 4266, 7930, 3170, 4910, 9774]
    rows = [{"task_id": t, "phase_id": p} for t in range(2) for p in range(1, 4) for _ in range(t + p)]
    stream = common.cell_balanced_stream(rows, 5)
    assert [next(stream) for _ in range(12)] == [12, 0, 2, 7, 10, 3, 0, 8, 14, 6, 4, 1]


def test_mix_rejects_unknown_kinds():
    with pytest.raises(ValueError):
        continual_data.parse_mix("anchor=5,chunk1=2")
