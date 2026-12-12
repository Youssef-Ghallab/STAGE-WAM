# Verification of the refactor

This repository was cut from the research code that produced the published 3-chunk LIBERO-Long run. It keeps only the code that
run executed, and leaves the numerical code unchanged. These checks were run against that run's code and its stored outputs
(2026-12-12).

## Removed

- The other suites' own research pipelines. Goal, Object and Spatial were added back afterwards as configurations of this
  pipeline (see "Suites" below).
- Baselines.
- The chunk-1 replay variant.
- Value-head training.
- The `--init-net` and replicated-optimizer branches.
- The `native` and `lownoise50` distillation-sigma modes.
- Weights & Biases as a requirement; logging is now optional.

## Same functions, same values (CPU)

Old and new code were run side by side on the same inputs, and every output was equal:

- the microbatch schedule of both trainers;
- the distillation sigma plan;
- the role and frame loss weights;
- the native, replay and focus-weighted replay draws;
- the cell-balanced anchor stream;
- the task texts and phase counts (texts sha256 `accc9f99…`).

`tests/test_recipe.py` pins these values.

## Same outputs on the real data (CPU)

| Step | Rebuilt from | Compared with | Result |
|---|---|---|---|
| labels: merge → monotone → dense | the run's raw judge output (25,496 frames) | the `dense_labeled.jsonl` training used | byte-identical (sha256 `485969e0…`) |
| `star.data.base` | demos + dense labels | the base run's `data/` | every file identical except absolute paths in the evaluation rows; normalization sha256 `f046775a…` |
| `star.data.stage` (task 6) | demos + labels + base data | stage 1's `data/` and union T5 cache | identical except absolute paths; `text_embeddings.pt` byte-identical |
| `star.replay.export` | stage 1's 2,880 rollouts | stage 1's replay export | 23,040 HDF5 datasets equal; per-file sha256 equal |
| `star.vfd.weights` + `star.vfd.focus` | stage 1's VFD score files | stage 1's `cell_weights.json`, `focus.json` | equal (only recorded paths differ) |
| `star.eval.convert` | stage 1's update-250 `net_bf16.pt` | the `model.pt` that was evaluated | 574 tensors equal, same order and dtype |
| `star.eval.metrics` | the run's per-task successes | published FWT / NBT / AUC | 87.2 / 6.9 / 82.0 |

One finding came out of these checks. The monotone relabelling breaks ties with the judge's phase probabilities, which it reads
from `<dir>/judge/labels_v3_fewshot`. The original code silently fell back to another tie-break when that folder was missing, which
changed 85 of the 25,496 labels. The refactored code refuses to run without the probabilities.

## GPU

`scripts/smoke.sh` runs every GPU step with tiny numbers on one 8-GPU node (ai-04r, AMD MI210, ROCm), starting from the
complete LIBERO-Long base (step 1500) for the continual stage. It passed on 2026-12-13 (8 MI210, 31 min for the stage-1 part):

| Step | Result |
| --- | --- |
| base training, 2 updates, then resume to 3 | checkpoints written, resume loaded optimizer state |
| stage 1: T5 embeddings, normalization gate, stage data | written, gate passed |
| teacher anchors (8 ranks), 3-chunk rollouts, export, verify | replay written and verified |
| continual trainer, 2 updates | checkpoint written |
| VFD dev anchors and scores | focus weights written |
| VFD-focused resume 2 -> 3 | checkpoint written |
| conversion to the evaluator's model.pt (574 keys) | written |
| closed-loop evaluation, tasks 0-6, 1 episode each | ran to completion (success counts are meaningless after 3 updates) |

The smoke run checks that the pipeline runs, not the numbers: it uses 24 anchors per task, a 240-sample batch and 1 evaluation
episode. The CPU equivalence checks above cover the numbers.

Two problems found while running it are fixed in the scripts. Stage 1 now starts from the final step of the base it is given
(`BASE_START_STEP` in `scripts/smoke.sh`), not from the step the smoke base training stopped at. Every `torchrun` launch is now
preceded by a GPU check with a 300 s timeout (`gpu_preflight` in `scripts/env.sh`), because on one node a rank never created its
first GPU tensor and the job hung until the time limit.

## Suites (added 2026-12-13, CPU)

Goal, Object and Spatial run the same pipeline as LIBERO-Long with their own tasks, phase texts and few-shot references. None of
them has been trained or evaluated with this code. What was checked:

| Check | Result |
| --- | --- |
| phase texts of `src/star/suites/<suite>.py` against the research modules (Goal: `anchor_generation/data.py` + `judge_phases_v2` for tasks 0-4, `goal_tasks_5_9.py` for 5-9; `object_tasks.py`; `spatial_tasks.py`) | every task text, phase text, judge text and prompt identical; hashes equal the frozen records (Object `49dec02d…`, Spatial v2 `027d35c7…`) |
| task lists against the patched `cosmos_policy` instruction table and LIBERO's benchmark (language and demo file name) | identical for all four suites |
| few-shot selections, converted unchanged to the repo format | every reference image extracted from the demos matches its confirmed sha256; no reference comes from a dev episode |
| split, frame manifest, judge frames on the public demos (`nvidia/LIBERO-Cosmos-Policy` @ `b463cbd5`) | one dev episode per task; 5 time phases; judge frames Goal 13,671, Object 16,970, Spatial 13,318 (Spatial = its earlier labelling run) |
| normalization gate, base statistics from the training demos of tasks 0-5 | Object passes (worst 3.3% of frames); Goal tasks 7 / 9 and Spatial tasks 6 / 7 / 9 leave the range, so those suites set `NORM_POLICY=keep` (Goal: the Goal runs' decision; Spatial: no decision recorded, `keep` follows Goal) |
| LIBERO-Long after the change, against the previous commit | split, frame manifest, judge frames and base data identical apart from the output folder and the code hash in the manifest |

The judge prompt for 5-phase suites says "five progress phases", as in the original Goal prompt; LIBERO-Long's prompt is unchanged.
Labels made with `scripts/labels.sh` for these suites are a new draw of the judge, not the labels of the earlier Goal, Object or
Spatial runs.
