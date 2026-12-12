#!/usr/bin/env bash
# Closed-loop evaluation on the active suite (SUITE) of one checkpoint: 50 episodes per task, seed 195, the frozen cosmos_policy evaluator.
#
#   scripts/evaluate.sh CHECKPOINT STATS TASKS OUT_DIR
#     CHECKPOINT  net_bf16.pt (converted to OUT_DIR/model.pt first) or an evaluator-format model.pt
#     STATS       the normalization the model trained with (<run data>/normalization.json)
#     TASKS       LO-HI, e.g. 0-6
# Tasks are dealt round-robin over the allocated GPUs (one evaluator process per GPU). Writes OUT_DIR/eval_task<t>.log and
# OUT_DIR/results.json (star.eval.results). Usable inside another job (sourced env) or on its own allocation.
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"

evaluate() {
  local ckpt=$1 stats=$2 tasks=$3 out=$4
  mkdir -p "$out"
  need "$ckpt" "$stats" "$T5_PKL"
  if [[ "$ckpt" == *net_bf16.pt ]]; then
    [[ -s "$out/model.pt" ]] || star eval.convert "$ckpt" "$out/model.pt" --reference-model-pt "$REFERENCE_MODEL_PT" || return 5
    ckpt=$out/model.pt
  fi
  local lo=${tasks%-*} hi=${tasks#*-} pids=() gpu status=0
  platform_env; reset_gpu_masks
  for ((gpu=0; gpu<GPUS; gpu++)); do
    (
      sim_env "$gpu"
      for ((t=lo+gpu; t<=hi; t+=GPUS)); do
        eval_one_task "$t" "$ckpt" "$stats" "$out" > "$out/eval_task$t.log" 2>&1 || exit 1
      done
    ) &
    pids+=($!)
  done
  for pid in "${pids[@]}"; do wait "$pid" || status=1; done
  star eval.results --logs "$out" --tasks "$tasks" --out "$out/results.json" --label "$ckpt" || status=1
  return $status
}

eval_one_task() {   # $1 task, $2 model.pt, $3 stats, $4 out dir; runs inside a sim_env subshell
  local xvfb=
  if [[ "$MUJOCO_GL" == glx && -z "${DISPLAY:-}" ]]; then   # software GL through a private X server (clusters without EGL)
    exec 3>"$TMP_ROOT/display-$1"
    LD_LIBRARY_PATH="${XVFB_LIBS:+$XVFB_LIBS:}${LD_LIBRARY_PATH:-}" "${XVFB_BIN:-Xvfb}" -displayfd 3 -screen 0 1280x1024x24 -ac -nolisten tcp &
    xvfb=$!
    for _ in $(seq 50); do [[ -s "$TMP_ROOT/display-$1" ]] && break; sleep 0.2; done
    export DISPLAY=":$(cat "$TMP_ROOT/display-$1")" LIBGL_ALWAYS_SOFTWARE=true GALLIUM_DRIVER=${GALLIUM_DRIVER:-softpipe} LP_NUM_THREADS=${LP_NUM_THREADS:-4}
  fi
  ( cd "$SOURCE_DIR" && BASE_DATASETS_DIR=$STAR_DATASETS "$PY_SIM" -m cosmos_policy.experiments.robot.libero.run_libero_eval \
      --config cosmos_predict2_2b_480p_libero_base_stage_inference_only --ckpt_path "$2" --config_file cosmos_policy/config/config.py \
      --task_suite_name $SUITE --task_ids_to_run "$1" --dataset_stats_path "$3" --t5_text_embeddings_path "$T5_PKL" \
      --use_wrist_image True --use_proprio True --normalize_proprio True --unnormalize_actions True --trained_with_image_aug True \
      --chunk_size 16 --num_open_loop_steps 16 --render_only_on_query True --num_trials_per_task "$EVAL_EPISODES" --episode_start 0 \
      --seed 195 --randomize_seed False --deterministic True --use_variance_scale False --num_denoising_steps_action 5 \
      --use_jpeg_compression True --flip_images True --data_collection False --replay_actions False --save_rollout_video False \
      --use_parallel_inference True --fail_on_error True --available_gpus 0 --parallel_timeout 1800 --num_queries_best_of_n 1 \
      --local_log_dir "$4/logs" --run_id_note "task$1" --use_wandb False )
  local status=$?
  [[ -n "$xvfb" ]] && kill "$xvfb" 2>/dev/null
  return $status
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  [[ $# == 4 ]] || { sed -n '2,9p' "$0"; exit 2; }
  evaluate "$@"
fi
