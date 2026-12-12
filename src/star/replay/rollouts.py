"""Teacher rollouts on one GPU: several (task, lo:hi) units in one process, the teacher loaded once.

Wraps cosmos_policy/scripts/generate_qwen_wam_rollouts.py (the patched upstream script, unmodified): registers the ten instructions of
the active suite as task set <suite>_all, and gives each unit the slice [lo:hi) of the script's own per-task anchor draw, numbering the
rollouts lo.. (chunk seeds depend on the rollout index, so a sharded run reproduces the unsharded one). star.replay.collect builds
the manifests afterwards.

  python -m star.replay.rollouts --units 0:0:60,1:0:60 --per-task 480 -- <arguments of `generate_qwen_wam_rollouts run`>
"""

import argparse
import sys
import time


def install_shard_slicing(g, per_task, current):
    """Make every row source of the script return only the current unit's slice [lo:hi) of its full per-task list.

    select_rows (qwen anchors) and load_sampled_rows (sampled_ground_truth seeds, the REGEN-seeded control) are both
    wrapped. Correction 2026-10-12: only select_rows was wrapped, so a sampled_ground_truth unit lo:hi rolled out all
    `per_task` seeds numbered lo..lo+per_task-1: units of one task overlapped, duplicated work (job 273261 timed out) and
    raced on the same rollout folders (a worker read a half-written metadata.json).
    """
    original_select, original_sampled = g.select_rows, g.load_sampled_rows

    def select_slice(rows, task_id, seed, count):
        full = original_select(rows, task_id, seed, count)
        assert count == per_task and len(full) == count
        return full[current['lo']:current['hi']]

    def sampled_slice(root, task_id, count):
        full = original_sampled(root, task_id, count)
        assert count == per_task and len(full) == count
        return full[current['lo']:current['hi']]

    g.select_rows, g.load_sampled_rows = select_slice, sampled_slice

def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--units', required=True, help='comma-separated task:lo:hi')
    parser.add_argument('--per-task', type=int, required=True, help='size of the per-task anchor draw (rollouts-per-task)')
    parser.add_argument('rest', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    rest = args.rest[1:] if args.rest[:1] == ['--'] else args.rest
    for forbidden in ('--task-id', '--rollouts-per-task', '--rollout-index-offset', '--skip-task-finalize'):
        if forbidden in rest:
            parser.error(f'{forbidden} is set by the worker')
    units = []
    for text in args.units.split(','):
        task, lo, hi = map(int, text.split(':'))
        if not 0 <= lo < hi <= args.per_task:
            parser.error(f'unit {text}: need 0 <= lo < hi <= {args.per_task}')
        units.append((task, lo, hi))

    import cosmos_policy.scripts.generate_qwen_wam_rollouts as g
    from cosmos_policy.config.experiment.libero_task_constants import (
        LIBERO_SUITE_TASK_ID_TO_DESCRIPTION,
    )

    # (1) all ten canonical tasks of the suite, in place so TASK_SETS and the argparse choices see them
    from star import tasks
    suite_tasks = {task_id: description.replace('_', ' ')
                   for task_id, description in LIBERO_SUITE_TASK_ID_TO_DESCRIPTION[tasks.SUITE].items()}
    if suite_tasks != tasks.TASKS:
        raise AssertionError(f'{tasks.SUITE} constants differ from tasks.TASKS')
    g.TASK_SETS[f'{tasks.SUITE}_all'] = suite_tasks
    g.TASKS = suite_tasks

    # (2) slice of the unchanged per-task draw
    current = {}
    install_shard_slicing(g, args.per_task, current)

    # (3) one model load per process
    if '--dry-run' not in rest:
        import cosmos_policy.experiments.robot.cosmos_utils as cosmos_utils
        original_get_model, cache = cosmos_utils.get_model, {}

        def cached_get_model(cfg, checkpoint_path=None):
            key = (str(checkpoint_path or cfg.ckpt_path), cfg.config)
            if key not in cache:
                cache[key] = original_get_model(cfg, checkpoint_path)
            return cache[key]

        cosmos_utils.get_model = cached_get_model

    started = time.time()
    for number, (task, lo, hi) in enumerate(units, 1):
        current.update(lo=lo, hi=hi)
        sys.argv = ['generate_qwen_wam_rollouts', 'run', '--task-id', str(task), '--rollouts-per-task', str(args.per_task),
                    '--rollout-index-offset', str(lo), '--skip-task-finalize', *rest]
        print(f'[worker] unit {number}/{len(units)}: task {task} rollouts {lo}:{hi} ({time.time() - started:.0f}s)', flush=True)
        g.main()
    print(f'[worker] done {len(units)} units in {time.time() - started:.0f}s', flush=True)

if __name__ == '__main__':
    main()
