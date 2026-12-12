#!/usr/bin/env bash
# Stage 0: the base model on tasks 0-5 of the active suite, trained jointly as policy, world model and anchor generator from the
# Cosmos-Predict2-2B-Video2World checkpoint. One 8-GPU node.
#
#   scripts/base.sh data        CPU: training data from the demos + phase labels, then T5 prompt embeddings (1 GPU)
#   scripts/base.sh train       updates 0 -> 1,000 (~48 h on 8 MI210)
#   scripts/base.sh resume      updates 1,000 -> 1,500, with the optimizer state of update 1,000 (~24 h)
#   scripts/base.sh eval        closed-loop evaluation of update 1,500 on tasks 0-5
#   scripts/base.sh import MODEL_PT   skip training: use the released stage-0 model.pt instead (after `data`)
# Output: $SUITE_ROOT/base/{data, text_embeddings, run-first, run, eval}. The published run was trained as train + resume; one
# uninterrupted run to 1,500 is the same recipe but not bit-identical (data order is re-seeded at the resume).
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
B=$SUITE_ROOT/base
mkdir -p "$B"

base_args() {
  echo --data-root "$B/data" --text-embeddings "$B/text_embeddings/text_embeddings.pt" --checkpoint "$VIDEO_CHECKPOINT" \
    --lr "$BASE_LR" --warmup-steps "$BASE_WARMUP" --mix "$BASE_MIX" --seed "$SEED" --loader-workers "$LOADER_WORKERS" \
    --effective-batch-size "$EFFECTIVE_BATCH" --microbatch-size "$MICROBATCH" --eval-every "$BASE_EVAL_EVERY" \
    --save-every "$BASE_SAVE_EVERY" --save-optimizer-every "$BASE_SAVE_EVERY" \
    --latent-cache "$B/latent_cache.pt" --eval-cache "$B/eval_transitions.pt" ${WANDB_PROJECT:+--wandb-project "$WANDB_PROJECT"} ${TRAIN_EXTRA:-}
}

case "${1:-}" in
  data)
    need "$LABELS"
    [[ -s "$B/data/manifest.json" ]] || star data.base --source "$DEMOS" --dense-labels "$LABELS" --output "$B/data" || die "base data"
    if [[ ! -s "$B/text_embeddings/text_embeddings.pt" ]]; then
      gpu_preflight 1   # T5-11B on one GPU
      star data.embeddings --prompts "$B/data/prompts.json" --reference-pkl "$T5_PKL" \
          --reference-prompt "turn on the stove and put the moka pot on it" --output "$B/text_embeddings/text_embeddings.pt" || die embeddings
    fi ;;
  train)
    verify_source; gpu_preflight "$GPUS"
    torchrun_star train.base $(base_args) --steps "$BASE_STEPS_FIRST" --output "$B/run-first" ;;
  resume)
    verify_source; gpu_preflight "$GPUS"
    ckpt=$B/run-first/checkpoints/step_$(printf %06d "$BASE_STEPS_FIRST")
    need "$ckpt/master_fp32_and_optimizer.pt"
    torchrun_star train.base $(base_args) --steps "$BASE_STEPS" --resume-from "$ckpt" --output "$B/run" ;;
  eval)
    gpu_preflight "$GPUS"
    bash "$REPO_ROOT/scripts/evaluate.sh" "$B/run/checkpoints/step_$(printf %06d "$BASE_STEPS")/net_bf16.pt" "$B/data/normalization.json" \
        0-5 "$B/eval" ;;
  import)
    need "${2:-}" "$B/data/normalization.json"
    star train.import_release "$2" --data "$B/data" --output "$B/run" --step "$BASE_STEPS" \
        --expected-normalization-sha256 f046775a5782e4c0992830c7f128d21292a7a42382d84d4235945455dc253551 ;;   # the released base
  *) sed -n '2,12p' "$0"; exit 2 ;;
esac
