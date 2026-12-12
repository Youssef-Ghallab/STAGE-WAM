#!/usr/bin/env bash
# GPU smoke test of the whole pipeline with tiny numbers (configs/smoke.env), on one 8-GPU node, ~2 h:
#   base training for 2 updates + a resume to 3, then continual stage 1 end to end (teacher anchors, rollouts, export, 2 updates,
#   VFD scores, focused resume to update 3, 1-episode evaluation of tasks 0-6).
#
#   scripts/smoke.sh BASE_DIR
#     BASE_DIR = a complete stage-0 directory (scripts/base.sh output: data/, text_embeddings/, run/, eval_transitions.pt), read only.
# Outputs: $RUNS_ROOT/smoke/<suite>/. The numbers it produces mean nothing; it checks that every step runs and every check passes.
export SMOKE=1
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
SRC=$(cd "${1:?usage: scripts/smoke.sh BASE_DIR}" && pwd)
need "$SRC/data/manifest.json" "$SRC/run/run.json" "$SRC/text_embeddings/text_embeddings.pt" "$SRC/eval_transitions.pt"
B=$SUITE_ROOT/base
mkdir -p "$B"
for name in data text_embeddings run eval_transitions.pt; do [[ -e "$B/$name" ]] || ln -s "$SRC/$name" "$B/$name"; done

stamp "smoke 1/3: base training, 2 updates"
[[ -s "$B/run-first/checkpoints/step_000002/master_fp32_and_optimizer.pt" ]] || bash "$REPO_ROOT/scripts/base.sh" train || die "base train"
stamp "smoke 2/3: base resume to 3"
[[ -e "$B/run-resume-smoke/run.json" ]] || {
  verify_source; gpu_preflight "$GPUS"
  torchrun_star train.base --data-root "$B/data" --text-embeddings "$B/text_embeddings/text_embeddings.pt" --checkpoint "$VIDEO_CHECKPOINT" \
      --lr "$BASE_LR" --warmup-steps "$BASE_WARMUP" --mix "$BASE_MIX" --seed "$SEED" --effective-batch-size "$EFFECTIVE_BATCH" \
      --microbatch-size "$MICROBATCH" --eval-every 3 --save-every 3 --save-optimizer-every 3 --latent-cache "$B/latent_cache.pt" \
      --eval-cache "$B/eval_transitions.pt" $TRAIN_EXTRA --steps 3 --resume-from "$B/run-first/checkpoints/step_000002" \
      --output "$B/run-resume-smoke" || die "base resume"
}
stamp "smoke 3/3: continual stage 1"
# stage 1 starts from the linked complete base model, not from the 3-update smoke resume
export BASE_START_STEP=$("$PY_TRAIN" -c 'import json,sys; print(json.load(open(sys.argv[1]))["steps_completed"])' "$SRC/run/run.json")
bash "$REPO_ROOT/scripts/stage.sh" 1 || die "stage 1"
stamp "smoke test passed: $SUITE_ROOT"
