# Stage-anchored replay on LIBERO

Continual learning of a world-action model (Cosmos Policy, Predict2-2B / T5) on LIBERO without stored old-task data: a base model on
tasks 0-5 of a suite, then four continual stages that learn tasks 6, 7, 8 and 9. The repository reproduces the 3-chunk LIBERO-Long run
and is configured for all four LIBERO suites (see [Suites](#suites)); LIBERO-Long is the default.

**Method, per stage.** The previous stage's model is frozen as the teacher and is also the student's starting point.

1. The teacher generates text-only *anchors* for every old task and phase: proprio plus wrist and third-person images, conditioned
   on a phase prompt.
2. It rolls out 3 chunks (48 steps) from each anchor in its own world model.
3. The student trains for 200 updates. Half of every batch is the new task's demonstrations (anchor, policy and world-model
   samples). The other half is replay:
   - *anchor distillation*: the student's anchor prediction matches the teacher's at the same noisy input;
   - *policy* and *dynamics rehearsal* on the teacher's rollouts.
4. *VFD resampling*: the velocity-field disagreement between teacher and student on held-out anchors scores every task × phase
   cell. Training then resumes from update 200, with its optimizer state, to update 250, and draws 75% of the replay from the
   cells weighted by that disagreement.

## Expected results

Success in % (50 closed-loop episodes per task, seed 195), end-of-stage checkpoints:

| after stage | t0 | t1 | t2 | t3 | t4 | t5 | t6 | t7 | t8 | t9 | old tasks |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 (base)  | 98 | 94 | 76 | 94 | 86 | 100 | | | | | |
| 1         | 92 | 92 | 66 | 94 | 82 | 96 | 86 | | | | 87.0 |
| 2         | 98 | 76 | 72 | 98 | 68 | 94 | 82 | 92 | | | 84.0 |
| 3         | 86 | 80 | 74 | 82 | 74 | 96 | 88 | 100 | 64 | | 85.0 |
| 4         | 76 | 64 | 4 | 68 | 76 | 100 | 78 | 100 | 68 | 82 | 70.4 |

**FWT 87.2, NBT 6.9, AUC 82.0.** Compute them with `python -m star.eval.metrics --runs-root $RUNS_ROOT/libero_10` (definitions in
[src/star/eval/metrics.py](src/star/eval/metrics.py)).

## Suites

Set `SUITE` in `configs/cluster.env`, or per command (`SUITE=libero_goal scripts/submit.sh all`). Every suite uses the same recipe
(`configs/recipe.env`) and the same split: base = tasks 0-5, stages learn tasks 6-9 in LIBERO's order. Outputs go to
`$RUNS_ROOT/<suite>/`.

| `SUITE` | Suite | Phases per task | Phase texts | Few-shot references | New task outside the base's proprio range |
|---|---|---|---|---|---|
| `libero_10` (default) | LIBERO-Long | 8 (two-object tasks) or 6 | user-approved 2026-10-14 | 72, confirmed 2026-10-14 | no (tasks 6-9 pass) |
| `libero_goal` | LIBERO-Goal | 5 | the texts of the Goal runs (2026-09-25; task 7 = burner ignition) | 50, confirmed 2026-09-25 | task 7 (71% of frames), task 9 (29%): `keep` |
| `libero_object` | LIBERO-Object | 5 | user-approved 2026-10-12 | 50, confirmed 2026-10-12 | no (worst: task 6, 3.3% < 5%) |
| `libero_spatial` | LIBERO-Spatial | 5 | v2, user-approved 2026-10-24 | 50, confirmed 2026-10-23 | tasks 6 / 7 / 9 (8 / 21 / 37%): `keep` |

Each suite has `src/star/suites/<suite>.py` (tasks, phase texts, frozen text hash), `configs/suites/<suite>.env` (demo folder,
few-shot file, normalization policy) and `configs/fewshot/<suite>.json`. `NORM_POLICY=keep` lets a new task whose proprio leaves the
base's [-1, 1] range enter unclipped instead of stopping the stage.

## Layout

```
src/star/
  tasks.py            the active suite's tasks (STAR_SUITE): re-exports suites/<suite>.py
  suites/             per suite: the ten tasks, their phase texts (frozen, hash-checked), base/stage split
  labels/             phase labels: split, frames, Qwen3.8-27B judge (vLLM), monotone relabelling, dense labels, few-shot references
  data/               training data of the base and of each stage, T5 prompt embeddings, normalization gate
  model/              the anchor-capable Cosmos Policy model, batch packing
  train/              base trainer (stage 0), continual trainer (stages 1-4), shared machinery, ZeRO-1 optimizer
  replay/             teacher anchors, rollouts in the teacher's world model, export to the loader's replay format
  vfd/                VFD scores, cell weights, focus distribution
  eval/               checkpoint conversion, evaluator log counts, FWT / NBT / AUC
scripts/              env.sh (sourced), labels.sh, base.sh, stage.sh, evaluate.sh, submit.sh, smoke.sh
configs/              recipe.env (every hyperparameter), cluster.env.example, smoke.env, suites/<suite>.env, fewshot/<suite>.json,
                      source-manifest.json
patches/ tools/       cosmos_policy = upstream REGEN @ ccee162 + patches/, built and hash-checked by tools/build_source.py
env/                  pinned pip requirements of the training and simulation environments
tests/                CPU tests (pytest)
```

## Setup

1. **Environments.** You need two interpreters, which may be the same environment:
   - `PY_TRAIN`: torch with GPU support plus [env/requirements-train.txt](env/requirements-train.txt). It runs training, anchor
     generation and conversion.
   - `PY_SIM`: LIBERO, robosuite and MuJoCo plus [env/requirements-sim.txt](env/requirements-sim.txt). It runs rollouts,
     VFD scoring and evaluation.

   Phase labelling needs a third, `PY_VLLM`. The published labels used `vllm 0.31.0`, `torch 2.13.0+cu129` and
   `transformers 5.17.0`, with tensor parallelism over 4 GPUs. Do not install transformer-engine: `cosmos_policy` would switch to
   code paths this run never used.
2. **Patched cosmos_policy.**
   ```bash
   git clone https://github.com/ManishGovind/REGEN /path/to/REGEN
   python tools/build_source.py --upstream /path/to/REGEN      # -> build/source, 546 files checked against configs/source-manifest.json
   ```
3. **Cluster file.** Copy `configs/cluster.env.example` to `configs/cluster.env` and set:
   - `PLATFORM`, `ARTIFACTS`, `RUNS_ROOT` and the interpreters;
   - `SBATCH_ARGS` (partition, account, node exclusions).

   `MUJOCO_GL=egl` works on NVIDIA. Clusters without EGL use `MUJOCO_GL=glx`, and `scripts/evaluate.sh` then starts a private
   Xvfb (`XVFB_BIN`, `XVFB_LIBS`).

## Inputs (`$ARTIFACTS`)

| Path | What | Source |
|---|---|---|
| `datasets/LIBERO-Cosmos-Policy/success_only/<suite>_regen/` | the suite's demonstrations (10 HDF5 files) | `hf download nvidia/LIBERO-Cosmos-Policy --repo-type dataset --include "success_only/<suite>_regen/*" "success_only/t5_embeddings.pkl"` (checked at revision `b463cbd5`) |
| `datasets/LIBERO-Cosmos-Policy/success_only/t5_embeddings.pkl` | LIBERO's T5 instruction embeddings (rollouts, evaluation, encoder check) | same |
| `video2world/model-480p-16fps.pt` | Cosmos-Predict2-2B-Video2World, revision `f50c09f5`, sha256 `fbc4f05d…a6f0` (stage-0 initialization) | `nvidia/Cosmos-Predict2-2B-Video2World` |
| `weights/reference/model.pt` | the evaluator's key layout, used only to check converted checkpoints | `mgovind7/REGEN`, `Libero-goal/base-stage/model.pt` @ `3715ffa` |
| `weights/Qwen3.8-27B` | phase judge, revision `1d4bf0f2` (labelling only) | Hugging Face |
| `google-t5/t5-11b` in the HF cache | prompt embeddings of new phase prompts | Hugging Face |

`cosmos_policy`'s experiment configs also resolve the `nvidia/Cosmos-Policy-ALOHA-Predict2-2B` checkpoint at import time. It is
never used, but it must be in the HF cache.

## Run

```bash
scripts/submit.sh labels    # phase labels -> $RUNS_ROOT/<suite>/labels/<prefix>_dense/dense_labeled.jsonl (the default LABELS)
scripts/submit.sh base      # stage 0: data, 1,000 + 500 updates, evaluation of tasks 0-5
scripts/submit.sh stages    # stages 1-4, one whole-node job each (~20 h on 8 MI210), chained
python -m star.eval.metrics --runs-root $RUNS_ROOT/$SUITE
```

Every script skips the steps whose outputs are already complete. A failed or timed-out job is resubmitted unchanged, for example
`DEPENDENCY= scripts/submit.sh stages 3 4`. Outputs land in `$RUNS_ROOT/<suite>/{labels, base, stage1..stage4}`. In each stage folder:

- `train/`: updates 1-200;
- `vfd/`: the VFD scores and `focus.json`;
- `focus/`: updates 201-250, the stage's model;
- `eval/results.json`: the closed-loop evaluation.

**Shortcuts.**

- *Labels.* `scripts/labels.sh` rebuilds the labels from the judge. The judge samples (temperature 1), so a new labelling run is a
  new draw. The CPU steps after the judge are deterministic: given the published run's raw judge output
  (`labels_shard00_of_01.jsonl`), they rebuild the `dense_labeled.jsonl` that training used byte for byte (sha256 `485969e0…`).
- *Base model.* `scripts/base.sh data` then `scripts/base.sh import base.pt` starts the stages from the released stage-0 model
  instead of training it. The released models are on Hugging Face, `YoussefGhallab/libero-long`:
  - `base.pt`, `CL1.pt`, `CL2.pt` and `CL3.pt` are this recipe's stage 0-3 models;
  - `CL4.pt` is stage 4 at update 200, before VFD resampling.
- *Evaluation only.* Run `scripts/evaluate.sh CHECKPOINT data/normalization.json 0-9 OUT_DIR` with any `model.pt` or
  `net_bf16.pt`.

**Smoke test.** `sbatch <8-GPU flags> --wrap "bash scripts/smoke.sh $RUNS_ROOT/<suite>/base"` runs every GPU step with tiny numbers on
one node, in about 2 h:

- base training for 2 updates and a resume to 3;
- one complete continual stage (anchors, rollouts, export, 2 updates, VFD scores, focused resume, a 1-episode evaluation).

CPU tests: `PYTHONPATH=src:build/source pytest tests`.

## Privileged information

The phase judge sees one real reference frame per task × phase (72 for LIBERO-Long, 50 for the other suites) from *training*
demonstrations of all ten tasks. The few-shot selection is in `configs/fewshot/<suite>.json`, and the images are rebuilt from the demos and checked against their sha256 values.
These frames shape only the phase labels. No old-task frame enters the training of a continual stage: the old tasks reach the
student only through the frozen teacher. Old-task dev episodes are read for evaluation metrics only.

## Provenance

The code was refactored from the research repository that produced the run. [docs/VERIFICATION.md](docs/VERIFICATION.md) records
what was checked against that run's code and outputs.
