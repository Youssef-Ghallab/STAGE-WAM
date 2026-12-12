"""star.replay.export and star.replay.collect on synthetic teacher rollouts (CPU, no model): structure, the quaternion guard,
renormalized predicted quaternions, manifest rebuilding and the normalization hash check."""
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import h5py
import numpy as np
from PIL import Image



def jpeg(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.full((16, 16, 3), value, np.uint8)).save(path, format='JPEG')


def build(root, bad_norm=None, per_task=4, chunks=2, tasks=(0, 1), scale_predicted=None):
    rows = []
    descriptions = {0: 'open the middle drawer of the cabinet', 1: 'put the bowl on the stove'}
    for task in tasks:
        for i in range(per_task):
            rid = f'task_{task}_rollout_{i:02d}'
            d = root / f'task_{task}' / f'rollout_{i:02d}'
            rng = np.random.default_rng(task * 100 + i)
            actions = rng.normal(size=(chunks, 16, 7)).astype(np.float32)
            q = rng.normal(size=(chunks + 1, 4)); q /= np.linalg.norm(q, axis=1, keepdims=True)
            if bad_norm is not None and (task, i) == (1, 0):
                q[2] *= bad_norm  # predicted (non-anchor) row far from unit norm
            if scale_predicted is not None:
                q[1:] *= scale_predicted  # every predicted row off unit norm, inside the guard (as real teachers produce)
            proprio = np.concatenate([rng.normal(size=(chunks + 1, 5)), q], axis=1).astype(np.float32)
            d.mkdir(parents=True, exist_ok=True)
            np.save(d / 'actions.npy', actions); np.save(d / 'proprio.npy', proprio)
            frames = []
            for c in range(chunks + 1):
                for view in ('primary', 'wrist'):
                    jpeg(d / f'frame_{c:02d}_{view}.jpg', 10 * c + (5 if view == 'wrist' else 0))
                frames.append(dict(primary_image=f'task_{task}/rollout_{i:02d}/frame_{c:02d}_primary.jpg',
                                   wrist_image=f'task_{task}/rollout_{i:02d}/frame_{c:02d}_wrist.jpg'))
            rows.append(dict(rollout_id=rid, task_id=task, task_description=descriptions[task], chunks=chunks,
                             actions_per_chunk=16, action_dim=7, actions=f'task_{task}/rollout_{i:02d}/actions.npy',
                             proprio=f'task_{task}/rollout_{i:02d}/proprio.npy', frames=frames,
                             uses_observed_proprio=False))
    (root / 'manifest.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))


def run(*args, expect_ok=True):
    result = subprocess.run([sys.executable, '-m', 'star.replay.export', *map(str, args)], capture_output=True, text=True)
    assert (result.returncode == 0) == expect_ok, (result.returncode, result.stdout, result.stderr[-800:])
    return result


def test_export():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / 'stats.json').write_text('{"synthetic": "normalization"}\n')
        stats_sha = hashlib.sha256((tmp / 'stats.json').read_bytes()).hexdigest()
        stats = ['--base-stats', tmp / 'stats.json', '--base-stats-sha256', stats_sha]
        stats_sha_flag = stats[2:]
        # 1. clean rollouts: nothing excluded, verify passes, structure as the loader expects
        build(tmp / 'clean')
        run('--rollouts', tmp / 'clean', '--out', tmp / 'out_clean', '--keep-chunks', 2, '--tasks', '0-1', '--anchor-source', 'generated', '--per-task', 4, *stats)
        run('--verify', '--out', tmp / 'out_clean', *stats_sha_flag)
        manifest = json.loads((tmp / 'out_clean/manifest.json').read_text())
        assert [f['demos'] for f in manifest['files']] == [4, 4] and all(not f['excluded_rollouts'] for f in manifest['files'])
        with h5py.File(tmp / 'out_clean/replay/put_the_bowl_on_the_stove_demo.hdf5') as f:
            demo = f['data/demo_0']
            assert demo['actions'].shape == (33, 7) and demo['robot_states'].shape == (33, 9)
            assert list(demo['valid_chunk_start_indices'][:]) == [0, 16]
            assert not ({'success', 'rewards', 'dones', 'values'} & set(demo))
        # 2. one outlier: excluded and recorded when the allowed fraction covers it, export aborts otherwise
        build(tmp / 'bad', bad_norm=1.6)
        run('--rollouts', tmp / 'bad', '--out', tmp / 'out_strict', '--keep-chunks', 2, '--tasks', '0-1', '--anchor-source', 'generated', *stats, expect_ok=False)
        run('--rollouts', tmp / 'bad', '--out', tmp / 'out_bad', '--keep-chunks', 2, '--tasks', '0-1', '--anchor-source', 'generated',
            '--max-excluded-fraction', 0.3, '--per-task', 4, *stats)
        run('--verify', '--out', tmp / 'out_bad', *stats_sha_flag)
        manifest = json.loads((tmp / 'out_bad/manifest.json').read_text())
        task1 = [f for f in manifest['files'] if f['task_id'] == 1][0]
        assert task1['demos'] == 3 and task1['rollouts_available'] == 4
        assert [e['rollout_id'] for e in task1['excluded_rollouts']] == ['task_1_rollout_00'], task1['excluded_rollouts']
        # 3. collect_rollouts.py rebuilds the manifests from per-rollout metadata.json (what rollout_worker leaves behind)
        rows = [json.loads(line) for line in (tmp / 'clean/manifest.jsonl').read_text().splitlines()]
        for row in rows:
            (tmp / 'clean' / f'task_{row["task_id"]}' / f'rollout_{int(row["rollout_id"].rsplit("_", 1)[1]):02d}' / 'metadata.json').write_text(json.dumps(row))
        original = (tmp / 'clean/manifest.jsonl').read_text()
        (tmp / 'clean/manifest.jsonl').unlink()
        subprocess.run([sys.executable, '-m', 'star.replay.collect', str(tmp / 'clean'), '--tasks', '0-1', '--per-task', '4'], check=True, capture_output=True)
        assert (tmp / 'clean/manifest.jsonl').read_text() == original
        (tmp / 'clean/task_1/rollout_03/metadata.json').unlink()
        missing = subprocess.run([sys.executable, '-m', 'star.replay.collect', str(tmp / 'clean'), '--tasks', '0-1', '--per-task', '4'], capture_output=True, text=True)
        assert missing.returncode != 0 and 'missing' in (missing.stdout + missing.stderr)
        # 4. wrong per-task count is refused
        run('--rollouts', tmp / 'clean', '--out', tmp / 'out_count', '--keep-chunks', 2, '--tasks', '0-1', '--anchor-source', 'generated', '--per-task', 5, *stats, expect_ok=False)


def test_predicted_quaternions_are_renormalized():
    """Review 2026-10-08, defect 2: predicted rows are written as unit quaternions; the raw norms are still recorded."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / 'stats.json').write_text('{"synthetic": "normalization"}\n')
        stats = ['--base-stats', tmp / 'stats.json', '--base-stats-sha256', hashlib.sha256((tmp / 'stats.json').read_bytes()).hexdigest()]
        build(tmp / 'raw', scale_predicted=1.05)
        raw_proprio = np.load(tmp / 'raw/task_0/rollout_00/proprio.npy')
        common = ['--rollouts', tmp / 'raw', '--keep-chunks', 2, '--tasks', '0-1', '--anchor-source', 'generated', '--per-task', 4, *stats]
        run(*common, '--out', tmp / 'out_unit')
        run('--verify', '--out', tmp / 'out_unit', *stats[2:])
        with h5py.File(tmp / 'out_unit/replay/open_the_middle_drawer_of_the_cabinet_demo.hdf5') as f:
            states = f['data/demo_0/robot_states'][:]
        norms = np.linalg.norm(states[:, 5:9], axis=1)
        assert abs(norms[0] - 1) < 1e-5 and np.allclose(states[0], raw_proprio[0]), 'anchor row must be written as the rollout used it'
        assert np.all(abs(norms[[16, 32]] - 1) < 1e-5), norms[[16, 32]]      # predicted rows now unit
        assert np.allclose(states[16, :5], raw_proprio[1, :5]) and np.allclose(states[16, 5:9] * 1.05, raw_proprio[1, 5:9], atol=1e-5)
        assert np.allclose(states[1:16], states[0]) and np.allclose(states[17:32], states[16])  # repeated boundary rows follow
        manifest = json.loads((tmp / 'out_unit/manifest.json').read_text())
        pq = manifest['predicted_quaternion_norm']
        assert pq['renormalized'] is True and abs(pq['percentiles_0_1_50_99_100'][2] - 1.05) < 1e-3, pq  # raw norms recorded
        # the old behaviour stays available and is labelled
        run(*common, '--out', tmp / 'out_raw', '--keep-raw-quaternions')
        with h5py.File(tmp / 'out_raw/replay/open_the_middle_drawer_of_the_cabinet_demo.hdf5') as f:
            raw_norms = np.linalg.norm(f['data/demo_0/robot_states'][:, 5:9], axis=1)
        assert np.all(abs(raw_norms[[16, 32]] - 1.05) < 1e-5), raw_norms[[16, 32]]
        assert json.loads((tmp / 'out_raw/manifest.json').read_text())['predicted_quaternion_norm']['renormalized'] is False
        # the gross-error guard still works on the raw norms
        build(tmp / 'bad', bad_norm=1.6)
        run('--rollouts', tmp / 'bad', '--out', tmp / 'out_bad', '--keep-chunks', 2, '--tasks', '0-1', '--anchor-source', 'generated', *stats, expect_ok=False)


def test_wrong_normalization_hash_is_refused():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / 'stats.json').write_text('{"synthetic": "normalization"}\n')
        build(tmp / 'clean')
        result = run('--rollouts', tmp / 'clean', '--out', tmp / 'out', '--keep-chunks', 2, '--tasks', '0-1', '--anchor-source', 'generated',
                     '--base-stats', tmp / 'stats.json', '--base-stats-sha256', '0' * 64, expect_ok=False)
        assert 'base normalization changed' in result.stderr, result.stderr[-400:]
        assert not (tmp / 'out/READY').exists()
