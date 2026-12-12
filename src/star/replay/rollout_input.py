"""Teacher anchors (anchors.json of star.replay.anchors) -> the rollout input directory: images, metadata.jsonl and
proprio.jsonl, one row per anchor, keeping exactly --per-task anchors of each old task.

  python -m star.replay.rollout_input OUT anchors.json [...] --tasks 0-5 --per-task 480
"""

import argparse
import json
from pathlib import Path

import numpy as np

from star import tasks


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('out', type=Path)
    parser.add_argument('anchors', nargs='+', type=Path)
    parser.add_argument('--tasks', help='keep only tasks LO-HI (inclusive); other tasks are counted and skipped')
    parser.add_argument('--per-task', type=int, help='require exactly this many kept anchors per task')
    args = parser.parse_args()
    canonical = dict(tasks.TASKS)
    keep = None
    if args.tasks:
        lo, hi = map(int, args.tasks.split('-'))
        keep = set(range(lo, hi + 1))
    out = args.out
    (out / 'images').mkdir(parents=True, exist_ok=True)
    rows, sidecar, seen, skipped = [], [], set(), {}
    for path in args.anchors:
        for a in json.loads(path.read_text())['anchors']:
            if keep is not None and a['task_id'] not in keep:
                skipped[a['task_id']] = skipped.get(a['task_id'], 0) + 1
                continue
            sid = f"{path.parent.name}_{a['sample_id']}"
            if sid in seen:
                raise ValueError(f'duplicate {sid}')
            seen.add(sid)
            if a['task_description'] != canonical[a['task_id']]:
                raise ValueError(f'{sid}: task {a["task_id"]} is not canonical {canonical[a["task_id"]]!r}')
            if not (a.get('numeric_valid') and a.get('finite')) or a.get('uses_observed_proprio'):
                raise ValueError(f'{sid}: invalid or observed anchor state')
            proprio = np.asarray(a['proprio'], dtype=np.float64)
            proprio[5:9] /= np.linalg.norm(proprio[5:9])  # already corrected by the sampler; guard float drift
            links = {}
            for key in ('primary_image', 'wrist_image'):
                link = out / 'images' / f'{sid}_{key}{Path(a[key]).suffix}'
                if not link.exists():
                    link.symlink_to(Path(a[key]).resolve())
                links[key] = str(link.relative_to(out))
            rows.append(dict(sample_id=sid, task_id=a['task_id'], task_description=a['task_description'],
                             phase_id=a['phase_id'], progress=(a['phase_id'] - 0.5) / tasks.num_phases(a['task_id']),
                             prompt=a['prompt'],
                             source_anchor_record=str(path.resolve()), **links))
            sidecar.append(dict(sample_id=sid, task_id=a['task_id'], task_description=a['task_description'],
                                proprio=proprio.tolist(), quaternion_order='xyzw', uses_observed_proprio=False, **links))
    counts = {t: sum(r['task_id'] == t for r in rows) for t in sorted({r['task_id'] for r in rows})}
    if keep is not None and set(counts) != keep:
        raise ValueError(f'anchors cover tasks {sorted(counts)}, expected {sorted(keep)}')
    if args.per_task is not None and any(n != args.per_task for n in counts.values()):
        raise ValueError(f'per-task anchor counts {counts}, expected exactly {args.per_task} each')
    (out / 'metadata.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in rows))
    (out / 'proprio.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in sidecar))
    print(f'{len(rows)} anchors -> {out}; per task {counts}; skipped (other tasks) {dict(sorted(skipped.items()))}')

if __name__ == '__main__':
    main()
