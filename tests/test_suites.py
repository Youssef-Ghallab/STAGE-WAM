"""The four suites (CPU): frozen texts, instruction tables, config files, and with the demos present the split and the few-shot references.

The demo checks skip when $STAR_DATASETS/LIBERO-Cosmos-Policy/success_only/<suite>_regen is not downloaded.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from star.suites import SUITES, load

REPO = Path(__file__).resolve().parents[1]
DATASETS = Path(os.environ.get("STAR_DATASETS", Path(os.environ.get("ARTIFACTS", "")) / "datasets")) / "LIBERO-Cosmos-Policy/success_only"

FROZEN = {"libero_10": "accc9f99962fc2aa4c78f71a5849950fa8c58c572acdfd4174839a261d807f3d",       # user approval 2026-10-14
          "libero_goal": "873327f23077b7697bd2d3b3723c7b60eed045e7dd979121f6c2432554297b14",     # the Goal runs' texts (2026-09-25)
          "libero_object": "49dec02d655f8b4c5edec99920d1c2aa99ac58ce37a34a8299b7302139f9c319",   # user approval 2026-10-12
          "libero_spatial": "027d35c707db0eec240e342007fc559fe5592245b39c9e683a06b4361544875e"}  # v2, user approval 2026-10-24


@pytest.mark.parametrize("suite", SUITES)
def test_frozen_texts(suite):
    m = load(suite)
    assert m.SUITE == suite and m.texts_sha256() == m.TEXTS_SHA256 == FROZEN[suite]


@pytest.mark.parametrize("suite", SUITES)
def test_interface_split_and_prompts(suite):
    m = load(suite)
    assert sorted(m.TASKS) == list(range(10)) and m.BASE_TASKS == (0, 1, 2, 3, 4, 5) and m.STAGE_TASKS == (6, 7, 8, 9)
    for t in m.TASKS:
        k = m.num_phases(t)
        assert list(m.phases(t)) == list(range(1, k + 1))
        assert len(m.phase_descriptions(t)) == len(m.judge_phases(t)) == k
        assert len(set(m.phase_descriptions(t))) == len(set(m.judge_phases(t))) == k
        assert m.hdf5_name(t) == m.TASKS[t].replace(" ", "_") + "_demo.hdf5" or suite == "libero_10"
        for p in range(1, k + 1):
            assert m.phase_prompt(t, p).startswith(f"Task: {m.TASKS[t]}. Progress phase {p} of {k}: ")
        with pytest.raises(ValueError):
            m.phase_prompt(t, k + 1)
    assert m.cells([0, 1]) == {(t, p) for t in (0, 1) for p in m.phases(t)}


@pytest.mark.parametrize("suite", SUITES)
def test_tasks_match_cosmos_policy_instruction_table(suite):
    constants = pytest.importorskip("cosmos_policy.config.experiment.libero_task_constants")
    table = {t: d.replace("_", " ") for t, d in constants.LIBERO_SUITE_TASK_ID_TO_DESCRIPTION[suite].items()}
    assert table == load(suite).TASKS


@pytest.mark.parametrize("suite", SUITES)
def test_tasks_match_libero_benchmark(suite):
    benchmark = pytest.importorskip("libero.libero.benchmark")
    m = load(suite)
    bench = benchmark.get_benchmark_dict()[suite]()
    for t in m.TASKS:
        task = bench.get_task(t)
        assert task.language.lower() == m.TASKS[t] and m.hdf5_name(t) == task.name + "_demo.hdf5"


@pytest.mark.parametrize("suite", SUITES)
def test_suite_config_and_fewshot_selection(suite):
    m = load(suite)
    env = dict(line.split("#")[0].strip().split("=", 1) for line in (REPO / f"configs/suites/{suite}.env").read_text().splitlines()
               if line.strip() and not line.startswith("#"))
    assert env["SUITE"] == suite and env["EPISODE_PREFIX"] == m.EPISODE_PREFIX and env["DEMO_DIR"] == f"{suite}_regen"
    assert env["NORM_POLICY"] in ("", "keep", "clip")
    record = json.loads((REPO / env["FEWSHOT_SELECTION"]).read_text())
    assert record["status"] == "confirmed by user" and record["suite"] == suite and record["texts_sha256"] == m.TEXTS_SHA256
    assert sorted(record["selection"], key=int) == [str(t) for t in m.TASKS]
    for t, refs in record["selection"].items():
        assert sorted(refs, key=int) == [str(p) for p in m.phases(int(t))]
        for p, ref in refs.items():
            assert ref["sample_id"] == f"{m.EPISODE_PREFIX}_{t}_{ref['source_demo']}_frame_{ref['source_frame']:04d}"
            assert ref["agent_image"] == f"images/{ref['sample_id']}_agent.jpg" and set(record["image_sha256"][f"{t}:{p}"]) == {"agent_image", "wrist_image"}


def run_as(suite, code, *args):
    env = dict(os.environ, STAR_SUITE=suite, PYTHONPATH=os.pathsep.join([str(REPO / "src"), os.environ.get("PYTHONPATH", "")]))
    return subprocess.run([sys.executable, "-c", code, *map(str, args)], env=env, capture_output=True, text=True, check=True).stdout


@pytest.mark.parametrize("suite", SUITES)
def test_split_and_fewshot_references_from_demos(suite, tmp_path):
    demos = DATASETS / f"{suite}_regen"
    if not demos.is_dir():
        pytest.skip(f"{suite} demos not downloaded")
    out = run_as(suite, """
import json, sys
from argparse import Namespace
from pathlib import Path
from star import tasks
from star.labels import split, fewshot_gallery
demos, out, selection = map(Path, sys.argv[1:])
episodes, manifest = split.build(demos)
dev = {(e["task_id"], e["source_demo"]) for e in episodes if e["split"] == "dev"}
assert sorted(t for t, _ in dev) == list(range(10))
fewshot_gallery.localize(Namespace(selection=selection, demos=demos, output=out))      # raises on any image hash mismatch
record = json.loads((out / "fewshot_selection.json").read_text())
refs = [(int(t), r["source_demo"]) for t, ph in record["selection"].items() for r in ph.values()]
assert not set(refs) & dev, "a few-shot reference comes from a dev episode"
assert all(e["episode"].startswith(tasks.EPISODE_PREFIX + "_") for e in episodes)
print(tasks.SUITE, len(episodes), len(refs))
""", demos, tmp_path / "fewshot", REPO / f"configs/fewshot/{suite}.json")
    assert out.splitlines()[-1].split()[0] == suite
