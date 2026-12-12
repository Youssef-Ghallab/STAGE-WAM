"""star.tasks and the LIBERO-Long split (CPU). The LIBERO and demo checks skip when those are not installed / downloaded."""

import os
from pathlib import Path

import pytest

from star import tasks as lt

SOURCE = Path(os.environ.get("STAR_DATASETS", Path(os.environ.get("ARTIFACTS", "")) / "datasets")) / "LIBERO-Cosmos-Policy/success_only/libero_10_regen"


def test_order_and_split_of_tasks():
    assert sorted(lt.TASKS) == list(range(10)) and lt.BASE_TASKS + lt.STAGE_TASKS == tuple(range(10))
    assert lt.TASKS[0] == "put both the alphabet soup and the tomato sauce in the basket"
    assert lt.TASKS[9] == "put the yellow and white mug in the microwave and close it"


def test_bins_per_task_and_prompt_format():
    assert {t: lt.num_phases(t) for t in lt.TASKS} == {0: 8, 1: 8, 2: 6, 3: 6, 4: 8, 5: 6, 6: 8, 7: 8, 8: 8, 9: 6}
    for t in lt.TASKS:
        k = lt.num_phases(t)
        assert len(lt.phase_descriptions(t)) == len(lt.judge_phases(t)) == k
        for p in range(1, k + 1):
            prompt = lt.phase_prompt(t, p)
            assert prompt.startswith(f"Task: {lt.TASKS[t]}.") and f"Progress phase {p} of {k}: " in prompt
        with pytest.raises(ValueError):
            lt.phase_prompt(t, k + 1)
    with pytest.raises(ValueError):
        lt.phase_prompt(10, 1)
    with pytest.raises(ValueError):
        lt.phase_prompt(0, 0)


def test_texts_are_discriminative():
    """No phase text (training or judge) is shared by two tasks, and the bins of one task are all different (user, 2026-10-13)."""
    for texts in (lt.phase_descriptions, lt.judge_phases):
        seen = {}
        for t in lt.TASKS:
            assert len(set(texts(t))) == lt.num_phases(t), t
            for s in texts(t):
                assert s not in seen, (t, seen.get(s), s)
                seen[s] = t


def test_two_object_texts_name_both_objects_in_order():
    for t, (a, b, *_rest) in lt.TWO_OBJECTS.items():
        texts = lt.phase_descriptions(t)
        assert texts[0].startswith(f"The gripper is approaching the {a};") and f"the {b}" in texts[4]
        assert all(f"the {b}" in s for s in texts[:4]) and all(a in s for s in texts[5:7])


def test_tasks_match_libero_language_and_demo_files():
    benchmark = pytest.importorskip("libero.libero.benchmark")
    suite = benchmark.get_benchmark_dict()["libero_10"]()
    for t in lt.TASKS:
        task = suite.get_task(t)
        assert task.language.lower() == lt.TASKS[t], (t, task.language)
        assert lt.hdf5_name(t) == task.name + "_demo.hdf5"


@pytest.mark.skipif(not SOURCE.is_dir(), reason="LIBERO-Long demos not downloaded")
def test_split_has_one_disjoint_dev_episode_per_task():
    from star.labels import split as ps
    episodes, manifest = ps.build(SOURCE)
    assert manifest["episodes"] == len(episodes) == 376
    dev = {e["task_id"]: e["source_demo"] for e in episodes if e["split"] == "dev"}
    assert dev == {0: "demo_5", 1: "demo_5", 2: "demo_15", 3: "demo_5", 4: "demo_5", 5: "demo_5", 6: "demo_25", 7: "demo_5",
                   8: "demo_15", 9: "demo_5"}


@pytest.mark.skipif(not SOURCE.is_dir(), reason="LIBERO-Long demos not downloaded")
def test_frames_cover_every_frame_with_time_phases():
    import h5py
    from star.labels import frames as pf
    path = SOURCE / lt.hdf5_name(0)
    with h5py.File(path, "r") as handle:
        name = sorted(handle["data"].keys())[0]
        n = len(handle["data"][name]["actions"])
        rows = list(pf.episode_rows(handle, {"task_id": 0, "source_demo": name, "episode": f"long_0/{name}", "split": "train",
                                              "num_frames": n, "source_hdf5": str(path)}))
    assert len(rows) == n and rows[0]["progress"] == 0.0 and rows[-1]["progress"] == 100.0
    assert [r["time_phase_id"] for r in rows] == sorted(r["time_phase_id"] for r in rows)
    assert {r["time_phase_id"] for r in rows} == set(range(1, 9)) and all(r["progress_source"] == "time" for r in rows)


def test_frozen_texts_hash():
    """The phase texts were approved by the user on 2026-10-14 (phase_texts_frozen.json); any edit must be a new, recorded version."""
    assert lt.texts_sha256() == "accc9f99962fc2aa4c78f71a5849950fa8c58c572acdfd4174839a261d807f3d"
