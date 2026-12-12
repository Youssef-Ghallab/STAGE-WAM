#!/usr/bin/env bash
# Continual stage K (1-4) end to end: learns task 5+K of the suite while replaying tasks 0..4+K from the frozen previous-stage model.
# One 8-GPU node, ~20 h per stage on 8 MI210 (two stages fit a 72 h job). Every step writes into $SUITE_ROOT/stage<K>/ and is
# skipped when its output is complete, so a failed or timed-out job is simply resubmitted.
#
#   scripts/stage.sh K
#
#   1  prompts + T5 embeddings of the new task          embeddings/
#   2  normalization gate, stage data                   data/, text_embeddings/
#   3  teacher: anchors -> 3-chunk rollouts -> export   teacher/, rollouts/, replay/
#   4  200 updates on the stage mix                     train/
#   5  VFD scores on update 200 -> focus.json           vfd/
#   6  resume update 200 with its optimizer to 250,     focus/   (the stage's model, start and teacher of stage K+1)
#      75% of the replay draws from focus.json
#   7  closed-loop evaluation, tasks 0..5+K             eval/results.json
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
K=${1:?usage: scripts/stage.sh K   (1-4)}
[[ "$K" =~ ^[1-4]$ ]] || die "K must be 1-4"
TASK=$((5 + K)); OLD="0-$((TASK - 1))"; OLD_LIST=$(seq -s' ' 0 $((TASK - 1)))
S=$SUITE_ROOT/stage$K
B=$SUITE_ROOT/base
if [[ $K == 1 ]]; then
  PREV=$B; PREV_RUN=$B/run; START_STEP=${BASE_START_STEP:-$BASE_STEPS};   # smoke.sh: the linked base's final step
  PREV_OLD_EVAL=$B/eval_transitions.pt
else
  PREV=$SUITE_ROOT/stage$((K - 1)); PREV_RUN=$PREV/focus; START_STEP=$FOCUS_STEPS; PREV_OLD_EVAL=$PREV/eval_transitions_old.pt
  [[ $K == 2 ]] && PREV_OLD_EVAL=$B/eval_transitions.pt
fi
START_NET=$PREV_RUN/checkpoints/step_$(printf %06d "$START_STEP")/net_bf16.pt
DRIFT=$PREV_RUN/evaluations/step_$(printf %06d "$START_STEP")/anchors.json
mkdir -p "$S"
need "$START_NET" "$PREV/data/normalization.json" "$PREV_RUN/run.json" "$PREV/text_embeddings/text_embeddings.pt" "$LABELS"
stamp "stage $K: task $TASK, old tasks $OLD, start/teacher $START_NET"
verify_source
gpu_preflight "$GPUS"

# ---- 1. new-task prompts: computed by T5-11B, previous task's prompts reused from the previous cache (one recomputed as a check)
if [[ ! -s "$S/embeddings/text_embeddings.pt" ]]; then
  stamp "1. T5 embeddings"
  mkdir -p "$S/embeddings"
  star data.prompts --task "$TASK" --reuse-task "$((TASK - 1))" --output "$S/embeddings/prompts.json" || die prompts
  ( pin_gpu 0; star data.embeddings --prompts "$S/embeddings/prompts.json" --reuse "$PREV/text_embeddings/text_embeddings.pt" \
      --output "$S/embeddings/text_embeddings.pt" ) || die embeddings
fi

# ---- 2. stage data (CPU)
if [[ ! -s "$S/data/manifest.json" ]]; then
  stamp "2. normalization gate + stage data"
  star data.normalization_check --stats "$PREV/data/normalization.json" --demo-dir "$DEMOS" --task-ids "$TASK" ${NORM_POLICY:+--policy "$NORM_POLICY"} \
      --out "$S/normalization-gate.json" || die "task $TASK leaves the frozen normalization range (see $S/normalization-gate.json)"
  star data.stage --task "$TASK" --source "$DEMOS" --dense-labels "$LABELS" --base-data "$PREV/data" --base-run "$PREV_RUN" \
      --extension-embeddings "$S/embeddings/text_embeddings.pt" --output "$S/data" --embeddings-output "$S/text_embeddings" || die "stage data"
fi
OLD_EVAL=$PREV_OLD_EVAL
if [[ $K -gt 1 ]]; then   # dev transitions of every old task: the previous list + the previous stage's new task
  OLD_EVAL=$S/eval_transitions_old.pt
  [[ -s "$OLD_EVAL" ]] || star data.merge_eval_transitions --inputs "$PREV_OLD_EVAL" "$PREV_RUN/eval_transitions_new_task.pt" \
      --output "$OLD_EVAL" || die "merge eval transitions"
fi

# ---- 3. replay from the frozen teacher (= the start model)
T=$S/teacher
if [[ ! -e "$S/replay/READY" ]]; then
  stamp "3. teacher replay"
  mkdir -p "$T"
  star replay.anchors record --net "$START_NET" --step "$START_STEP" --data-root "$S/data" --output "$T/teacher-sha256.json" || die "teacher record"
  [[ -s "$T/model.pt" ]] || star eval.convert "$START_NET" "$T/model.pt" --reference-model-pt "$REFERENCE_MODEL_PT" \
      --expect-step "$START_STEP" || die "teacher model.pt"
  if [[ ! -s "$T/anchors/teacher_anchors.pt" ]]; then
    platform_env; reset_gpu_masks
    torchrun_star replay.anchors generate --net "$START_NET" --video-checkpoint "$VIDEO_CHECKPOINT" --data-root "$S/data" \
        --text-embeddings "$S/text_embeddings/text_embeddings.pt" --tasks "$OLD" --seed-start "$ANCHOR_SEED_START" --seeds "$ANCHOR_SEEDS" \
        --sigma-floor "$ANCHOR_SIGMA_FLOOR" --calls "$ANCHOR_CALLS" --output "$T/anchors" || die "anchor generation"
    star replay.anchors merge --output "$T/anchors" --tasks "$OLD" --per-task "$ANCHORS_PER_TASK" || die "anchor merge"
  fi
  [[ -s "$T/rollout_input/metadata.jsonl" ]] || star_sim replay.rollout_input "$T/rollout_input" "$T"/anchors/rank*/anchors.json \
      --tasks "$OLD" --per-task "$ANCHORS_PER_TASK" || die "rollout input"
  units=(); for t in $OLD_LIST; do for ((lo=0; lo<ANCHORS_PER_TASK; lo+=ROLLOUT_UNIT)); do units+=("$t:$lo:$((lo + ROLLOUT_UNIT))"); done; done
  mkdir -p "$S/rollouts"
  platform_env; reset_gpu_masks
  ( cd "$SOURCE_DIR" && per_gpu "$S/rollouts/worker" '
      list=""; for ((i=GPU; i<${#units[@]}; i+=GPUS)); do list+="${units[i]},"; done
      [[ -z "$list" ]] || "$PY_SIM" -m star.replay.rollouts --units "${list%,}" --per-task "$ANCHORS_PER_TASK" -- \
        --task-set ${SUITE}_all --source qwen --qwen-data "$T/rollout_input" --qwen-proprio-manifest "$T/rollout_input/proprio.jsonl" \
        --qwen-image-orientation dataset --output "$S/rollouts" --checkpoint "$T/model.pt" --dataset-stats "$S/data/normalization.json" \
        --demo-data "$DEMOS" --t5-embeddings "$T5_PKL" --chunks "$ROLLOUT_CHUNKS" --action-conditioned-future \
        --future-denoising-steps 1 --value-denoising-steps 1 --seed "$ROLLOUT_SEED"' ) || die "rollouts (see $S/rollouts/worker_gpu*.log)"
  star_sim replay.collect "$S/rollouts" --tasks "$OLD" --per-task "$ANCHORS_PER_TASK" || die "collect rollouts"
  stats_sha=$(sha256sum "$S/data/normalization.json" | cut -d' ' -f1)
  star_sim replay.export --rollouts "$S/rollouts" --out "$S/replay" --keep-chunks "$ROLLOUT_CHUNKS" --tasks "$OLD" --anchor-source generated \
      --per-task "$ANCHORS_PER_TASK" --base-stats "$S/data/normalization.json" --base-stats-sha256 "$stats_sha" || die export
  star_sim replay.export --verify --out "$S/replay" --base-stats "$S/data/normalization.json" --base-stats-sha256 "$stats_sha" || die "export verify"
fi

trainer_args() {
  echo --stage-data "$S/data" --text-embeddings "$S/text_embeddings/text_embeddings.pt" --video-checkpoint "$VIDEO_CHECKPOINT" \
    --base-net "$START_NET" --teacher-record "$T/teacher-sha256.json" --replay-dir "$S/replay" \
    --teacher-anchors "$T/anchors/teacher_anchors.pt" --old-eval-transitions "$OLD_EVAL" \
    --lr "$STAGE_LR" --warmup-steps "$STAGE_WARMUP" --seed "$SEED" --mix "$STAGE_MIX" --loader-workers "$LOADER_WORKERS" \
    --effective-batch-size "$EFFECTIVE_BATCH" --microbatch-size "$MICROBATCH" --latent-cache "$S/latent_cache" \
    ${WANDB_PROJECT:+--wandb-project "$WANDB_PROJECT"} $([[ -s "$DRIFT" ]] && echo --drift-reference "$DRIFT") ${TRAIN_EXTRA:-}
}

# ---- 4. 200 updates
TRAIN_CKPT=$S/train/checkpoints/step_$(printf %06d "$STAGE_STEPS")
if [[ ! -s "$TRAIN_CKPT/master_fp32_and_optimizer.pt" ]]; then
  stamp "4. train $STAGE_STEPS updates"
  [[ ! -e "$S/train" ]] || mv "$S/train" "$S/train.failed-$(date +%s)"
  platform_env; reset_gpu_masks
  torchrun_star train.continual $(trainer_args) --steps "$STAGE_STEPS" --eval-every "$STAGE_EVAL_EVERY" --save-every "$STAGE_EVAL_EVERY" \
      --save-optimizer-every "$STAGE_EVAL_EVERY" --output "$S/train" || die "training"
fi

# ---- 5. VFD scores on update 200: teacher vs student velocity-field disagreement on held-out teacher anchors
V=$S/vfd
if [[ ! -s "$V/focus.json" ]]; then
  stamp "5. VFD scores"
  mkdir -p "$V"
  [[ -s "$V/student/model.pt" ]] || star eval.convert "$TRAIN_CKPT/net_bf16.pt" "$V/student/model.pt" \
      --reference-model-pt "$REFERENCE_MODEL_PT" --expect-step "$STAGE_STEPS" || die "student model.pt"
  if [[ ! -s "$V/dev_input/metadata.jsonl" ]]; then
    platform_env; reset_gpu_masks
    torchrun_star replay.anchors generate --net "$START_NET" --video-checkpoint "$VIDEO_CHECKPOINT" --data-root "$S/data" \
        --text-embeddings "$S/text_embeddings/text_embeddings.pt" --tasks "$OLD" --seed-start "$VFD_SEED_START" --seeds "$VFD_SEEDS" \
        --sigma-floor "$ANCHOR_SIGMA_FLOOR" --calls "$ANCHOR_CALLS" --output "$V/dev_anchors" || die "dev anchors"
    star replay.anchors merge --output "$V/dev_anchors" --tasks "$OLD" --per-task "$VFD_PER_TASK" || die "dev anchor merge"
    star_sim replay.rollout_input "$V/dev_input" "$V"/dev_anchors/rank*/anchors.json --tasks "$OLD" --per-task "$VFD_PER_TASK" || die "dev input"
  fi
  platform_env; reset_gpu_masks
  for mode in pair floor; do   # pair: teacher + student on the same noise; floor: the teacher twice (its own noise level)
    ( cd "$SOURCE_DIR" && per_gpu "$V/$mode" '"$PY_SIM" -m star.vfd.scores --mode '"$mode"' --anchors "$V/dev_input" \
        --teacher "$T/model.pt" --student "$V/student/model.pt" --stats "$S/data/normalization.json" --t5 "$T5_PKL" \
        --out "$V/'"$mode"'_$GPU.npz" --shard "$GPU" --num-shards "$GPUS" --steps "$VFD_DENOISING_STEPS" --seed "$VFD_SEED"' ) \
      || die "VFD $mode run (see $V/${mode}_gpu*.log)"
  done
  star vfd.weights --pair "$V"/pair_*.npz --floor "$V"/floor_*.npz --out "$V" || die "cell weights"
  star vfd.focus --cell-weights "$V/cell_weights.json" --replay-dir "$S/replay" --stats "$S/data/normalization.json" \
      --rollout-manifest "$S/rollouts/manifest.jsonl" --out "$V" --focus-share "$FOCUS_SHARE" || die "focus.json"
fi

# ---- 6. resume update 200 with its optimizer to 250, replay draws reweighted by focus.json
FINAL=$S/focus/checkpoints/step_$(printf %06d "$FOCUS_STEPS")/net_bf16.pt
if [[ ! -s "$FINAL" ]]; then
  stamp "6. VFD-focused resume $STAGE_STEPS -> $FOCUS_STEPS"
  [[ ! -e "$S/focus" ]] || mv "$S/focus" "$S/focus.failed-$(date +%s)"
  platform_env; reset_gpu_masks
  torchrun_star train.continual $(trainer_args) --steps "$FOCUS_STEPS" --eval-every 50 --save-every 50 --save-optimizer-every 50 \
      --resume-from "$TRAIN_CKPT" --replay-focus "$V/focus.json" --focus-share "$FOCUS_SHARE" --output "$S/focus" || die "focus resume"
fi

# ---- 7. closed-loop evaluation of the stage's model
if [[ ! -s "$S/eval/results.json" ]] || ! grep -q '"complete": true' "$S/eval/results.json"; then
  stamp "7. evaluation, tasks 0-$TASK"
  source "$REPO_ROOT/scripts/evaluate.sh"
  evaluate "$FINAL" "$S/data/normalization.json" "0-$TASK" "$S/eval" || die "evaluation"
fi
stamp "stage $K complete: $FINAL; results $S/eval/results.json"
