"""Export teacher rollouts as sparse replay in the native LIBERO loader format.

Input: manifest.jsonl rows of the rollout scripts (actions (K,16,7), proprio (K+1,9), K+1 primary / wrist JPEG frames).
Output: OUT/replay/<task>_demo.hdf5 (16k+1 storage rows, observations only at chunk boundaries; no reward, done, success or value
datasets), the stage's frozen normalization, manifest.json and READY (= the manifest's sha256).
  * --keep-chunks k keeps the first k chunks of every rollout (the published run: 3 chunks = 48 steps)
  * teacher-predicted quaternions are renormalized to unit norm (the anchor row stays as the rollout used it); a rollout whose raw
    predicted norm leaves |norm - 1| < 0.2 is excluded and recorded; more than --max-excluded-fraction (2%) excluded aborts the task

  python -m star.replay.export --rollouts ROLLOUTS --out REPLAY --keep-chunks 3 --tasks 0-5 --anchor-source generated --per-task 480 \
      --base-stats normalization.json --base-stats-sha256 SHA
  python -m star.replay.export --verify --out REPLAY --base-stats-sha256 SHA
"""

import argparse
import hashlib
import io
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np
from PIL import Image

VIEWS = {'primary_image': 'agentview_rgb_jpeg', 'wrist_image': 'eye_in_hand_rgb_jpeg'}

QUAT_NORMS = []

GROSS_NORM_GUARD = 0.2

FORBIDDEN = {'success', 'rewards', 'dones', 'teacher_value_targets', 'values'}

def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()

def require(condition, message):
    if not condition:
        raise ValueError(message)

def layout(k):
    rows = 16 * k + 1
    boundaries = np.arange(0, rows, 16, dtype=np.int64)
    return dict(rows=rows, boundaries=boundaries, row_boundary=np.minimum(np.arange(rows) // 16, k),
                obs_valid=np.isin(np.arange(rows), boundaries), action_valid=np.arange(rows) < rows - 1)

def load(root, record, k, renormalize=True):
    key = record['rollout_id']
    require(record['actions_per_chunk'] == 16 and record['chunks'] >= k, f'{key}: chunk shape')
    actions = np.load(root / record['actions'], allow_pickle=False).astype(np.float32)
    proprio = np.load(root / record['proprio'], allow_pickle=False).astype(np.float32)
    require(actions.shape == (record['chunks'], 16, 7) and proprio.shape == (record['chunks'] + 1, 9), f'{key}: arrays')
    require(np.isfinite(actions).all() and np.isfinite(proprio).all(), f'{key}: nonfinite')
    # The anchor row must be a unit quaternion; teacher-predicted rows are kept as predicted (not renormalized) and
    # only checked for gross errors. Norm statistics go into the manifest.
    norms = np.linalg.norm(proprio[:, 5:9], axis=1)
    require(abs(norms[0] - 1) < 1e-2, f'{key}: anchor quaternion norm {norms[0]:.4f}')
    if not np.all(abs(norms[:k + 1] - 1) < GROSS_NORM_GUARD):
        return None, norms[:k + 1]  # teacher-predicted row outside the gross-error guard: excluded and recorded
    QUAT_NORMS.append(norms[:k + 1])  # raw norms (before any renormalization) feed the manifest statistics
    if renormalize and k:
        # review 2026-10-08, defect 2: predicted rows carry the teacher's raw (non-unit) quaternions; the student would be
        # conditioned on and trained to predict off-manifold states while the simulator feeds unit quaternions.
        proprio = proprio.copy()
        proprio[1:k + 1, 5:9] = (proprio[1:k + 1, 5:9].astype(np.float64) / norms[1:k + 1, None]).astype(np.float32)
        require(np.all(abs(np.linalg.norm(proprio[1:k + 1, 5:9], axis=1) - 1) < 1e-5), f'{key}: renormalization failed')
    images = {view: [] for view in VIEWS}
    for frame in record['frames'][:k + 1]:
        for view in VIEWS:
            payload = (root / frame[view]).read_bytes()
            with Image.open(io.BytesIO(payload)) as image:
                require(image.format == 'JPEG' and image.mode == 'RGB', f'{key}: {view} format')
            images[view].append(np.frombuffer(payload, dtype=np.uint8))
    return (actions[:k], proprio[:k + 1], images), norms[:k + 1]

def write_task(path, root, records, k, anchor_source, max_excluded_fraction=0.02, renormalize=True):
    L = layout(k)
    loaded, excluded = [], []
    for record in records:
        payload, norms = load(root, record, k, renormalize)
        if payload is None:
            excluded.append(dict(rollout_id=record['rollout_id'], quaternion_norms=[round(float(n), 4) for n in norms]))
        else:
            loaded.append((record, payload))
    require(len(excluded) <= max_excluded_fraction * len(records),
            f'task {records[0]["task_id"]}: {len(excluded)}/{len(records)} rollouts outside the quaternion guard')
    require(loaded, f'task {records[0]["task_id"]}: every rollout excluded')
    partial = path.with_suffix('.partial.hdf5')
    with h5py.File(partial, 'w') as out:
        for name, value in dict(task_description=records[0]['task_description'], task_id=records[0]['task_id'],
                                synthetic_teacher_rollout=True, value_targets_valid=False, outcome_labels_valid=False,
                                sparse_boundary_supervision=True, anchor_source=anchor_source, chunks=k,
                                uses_observed_proprio=bool(records[0].get('uses_observed_proprio', False)),
                                storage_note=f'{L["rows"]} rows; observations valid only at chunk boundaries; '
                                             'last action row is zero padding; no outcome or value labels').items():
            out.attrs[name] = value
        data = out.create_group('data')
        for index, (record, (actions, proprio, images)) in enumerate(loaded):
            demo = data.create_group(f'demo_{index}')
            for name in ('rollout_id', 'source_sample_id', 'source_demo', 'source_progress', 'phase_id', 'prompt'):
                if record.get(name) is not None:
                    demo.attrs[f'source_{name}' if not name.startswith('source') else name] = record[name]
            demo.attrs['task_description'] = record['task_description']
            demo.create_dataset('actions', data=np.concatenate((actions.reshape(16 * k, 7), np.zeros((1, 7), np.float32))))
            demo.create_dataset('robot_states', data=proprio[L['row_boundary']])
            demo.create_dataset('observation_valid_mask', data=L['obs_valid'])
            demo.create_dataset('action_valid_mask', data=L['action_valid'])
            demo.create_dataset('valid_chunk_start_indices', data=L['boundaries'][:-1])
            demo.create_dataset('observation_action_indices', data=L['boundaries'])
            obs = demo.create_group('obs')
            for view, field in VIEWS.items():
                target = obs.create_dataset(field, (L['rows'],), dtype=h5py.vlen_dtype(np.dtype('uint8')))
                for row, b in enumerate(L['row_boundary']):
                    target[row] = images[view][b]
    validate(partial, len(loaded), k)
    partial.replace(path)
    return dict(path=str(path.resolve()), sha256=sha(path), task_id=records[0]['task_id'], demos=len(loaded),
                rollouts_available=len(records), excluded_rollouts=excluded,
                transitions=k * len(loaded), actions=16 * k * len(loaded))

def validate(path, demos, k):
    L = layout(k)
    with h5py.File(path, 'r') as f:
        require(bool(f.attrs['synthetic_teacher_rollout']) and not f.attrs['value_targets_valid'], f'{path}: markers')
        require(int(f.attrs['chunks']) == k and len(f['data']) == demos, f'{path}: counts')
        for key in f['data']:
            demo = f['data'][key]
            require(not (FORBIDDEN & set(demo)) and 'success' not in demo.attrs, f'{path}:{key}: fabricated labels')
            for name in ('observation_valid_mask', 'action_valid_mask'):
                np.testing.assert_array_equal(demo[name][:], L['obs_valid' if name.startswith('obs') else 'action_valid'])
            np.testing.assert_array_equal(demo['valid_chunk_start_indices'][:], L['boundaries'][:-1])
            require(demo['actions'].shape == (L['rows'], 7) and demo['robot_states'].shape == (L['rows'], 9), f'{key}: shape')

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--rollouts', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--keep-chunks', type=int, default=3)
    parser.add_argument('--tasks', default='0-5')
    parser.add_argument('--anchor-source', choices=('real', 'generated'))
    parser.add_argument('--per-task', type=int, help='require exactly this many rollouts per task')
    parser.add_argument('--max-excluded-fraction', type=float, default=0.02)
    parser.add_argument('--base-stats', type=Path, help='normalization file copied into the replay directory (export)')
    parser.add_argument('--base-stats-sha256', required=True, help='its required sha256')
    parser.add_argument('--keep-raw-quaternions', action='store_true',
                        help='write teacher-predicted quaternions as predicted (the pre-2026-10-08 behaviour) instead of renormalizing them')
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    if args.verify:
        manifest = json.loads((args.out / 'manifest.json').read_text())
        require((args.out / 'READY').read_text().strip() == sha(args.out / 'manifest.json'), 'stale READY')
        for entry in manifest['files']:
            require(sha(entry['path']) == entry['sha256'], f'{entry["path"]}: hash')
            validate(Path(entry['path']), entry['demos'], manifest['keep_chunks'])
        require(sha(args.out / 'replay/dataset_statistics.json') == args.base_stats_sha256, 'normalization changed')
        print(f'verified {len(manifest["files"])} replay files in {args.out}')
        return
    require(args.rollouts and args.anchor_source and args.base_stats, '--rollouts, --anchor-source and --base-stats are required')
    require(not (args.out / 'READY').exists(), f'{args.out} already exported')
    lo, hi = map(int, args.tasks.split('-'))
    rows = [json.loads(line) for line in (args.rollouts / 'manifest.jsonl').read_text().splitlines() if line.strip()]
    replay = args.out / 'replay'
    replay.mkdir(parents=True, exist_ok=True)
    files = []
    for task in range(lo, hi + 1):
        records = sorted((r for r in rows if r['task_id'] == task), key=lambda r: r['rollout_id'])
        require(records, f'no rollouts for task {task}')
        require(args.per_task is None or len(records) == args.per_task, f'task {task}: {len(records)} rollouts')
        name = records[0]['task_description'].replace(' ', '_') + '_demo.hdf5'
        files.append(write_task(replay / name, args.rollouts, records, args.keep_chunks, args.anchor_source,
                                args.max_excluded_fraction, renormalize=not args.keep_raw_quaternions))
        print(f'task {task}: {files[-1]["demos"]} rollouts ({len(files[-1]["excluded_rollouts"])} excluded by the '
              f'quaternion guard), {files[-1]["transitions"]} transitions', flush=True)
    require(sha(args.base_stats) == args.base_stats_sha256, 'base normalization changed')
    shutil.copyfile(args.base_stats, replay / 'dataset_statistics.json')
    manifest = dict(created_at=datetime.now(timezone.utc).isoformat(), rollouts=str(args.rollouts.resolve()),
                    rollout_manifest_sha256=sha(args.rollouts / 'manifest.jsonl'), anchor_source=args.anchor_source,
                    keep_chunks=args.keep_chunks, tasks=[lo, hi], quaternion_guard=GROSS_NORM_GUARD,
                    max_excluded_fraction=args.max_excluded_fraction, normalization=dict(source=str(args.base_stats), sha256=args.base_stats_sha256),
                    exporter_sha256=sha(__file__), files=files,
                    predicted_quaternion_norm=dict(percentiles_0_1_50_99_100=np.percentile(np.concatenate(
                        [n[1:] for n in QUAT_NORMS]), [0, 1, 50, 99, 100]).round(4).tolist() if args.keep_chunks else None,
                        renormalized=not args.keep_raw_quaternions,
                        note=('raw teacher-predicted norms measured before export; the written rows 16/32/48 are unit quaternions'
                              if not args.keep_raw_quaternions else
                              'teacher-predicted rows kept as predicted, not renormalized (--keep-raw-quaternions)')))
    (args.out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    (args.out / 'READY').write_text(sha(args.out / 'manifest.json') + '\n')
    print(f'exported {sum(f["demos"] for f in files)} rollouts to {replay}')

if __name__ == '__main__':
    main()
