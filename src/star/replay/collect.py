"""Build the per-task and overall manifest.jsonl from the rollout workers' per-rollout metadata.json; refuses missing rollouts.

  python -m star.replay.collect ROLLOUTS --tasks 0-5 --per-task 480
"""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--tasks', required=True)
    parser.add_argument('--per-task', type=int, required=True)
    args = parser.parse_args()
    lo, hi = map(int, args.tasks.split('-'))
    everything = []
    for task in range(lo, hi + 1):
        records = {}
        for path in (args.root / f'task_{task}').glob('rollout_*/metadata.json'):
            index = int(path.parent.name.rsplit('_', 1)[1])
            records[index] = json.loads(path.read_text())
        missing = sorted(set(range(args.per_task)) - set(records))
        extra = sorted(set(records) - set(range(args.per_task)))
        if missing or extra:
            raise SystemExit(f'task {task}: missing {missing[:10]} ({len(missing)}), unexpected {extra[:10]}')
        ordered = [records[i] for i in range(args.per_task)]
        for record in ordered:
            assert record['task_id'] == task and record['rollout_id'] == f'task_{task}_rollout_{record_index(record):02d}'
        (args.root / f'task_{task}/manifest.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in ordered))
        everything.extend(ordered)
    (args.root / 'manifest.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in everything))
    print(f'{len(everything)} rollouts for tasks {lo}-{hi} -> {args.root / "manifest.jsonl"}')

def record_index(record):
    return int(record['rollout_id'].rsplit('_', 1)[1])

if __name__ == '__main__':
    main()
