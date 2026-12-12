#!/usr/bin/env bash
# Phase labels for tasks 0-9 of the active suite (SUITE): every 4th frame judged by Qwen3.8-27B (vLLM, 4 GPUs), made monotone per episode, then
# spread to every frame. Output: $LABELS_ROOT/<prefix>_dense/dense_labeled.jsonl (the LABELS input of the training data).
#
#   scripts/labels.sh            (one node with >= 4 GPUs; steps already done are skipped)
#
# The judge sees one real few-shot reference per task x phase from TRAINING demos ($FEWSHOT_SELECTION), never a dev frame.
# Released labels: README "Inputs" (dense_labeled.jsonl) let you skip this step.
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
: "${PY_VLLM:?set PY_VLLM in configs/cluster.env}"
QWEN=${QWEN:-$ARTIFACTS/weights/Qwen3.8-27B}
QWEN_REVISION=1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0
L=${LABELS_ROOT:-$SUITE_ROOT/labels}
mkdir -p "$L"

stamp "1. split, frames, judge frames (CPU)"
[[ -s "$L/split/episodes.jsonl" ]] || star labels.split --source "$DEMOS" --output "$L/split" || die split
[[ -s "$L/frames.jsonl" ]] || star labels.frames --episodes "$L/split/episodes.jsonl" --output "$L/frames.jsonl" || die frames
[[ -s "$L/stride4/judge/frames_wrist.jsonl" ]] || star labels.judge_frames --frames "$L/frames.jsonl" --output "$L/stride4" || die judge frames
[[ -s "$L/fewshot/fewshot_selection.json" ]] || star labels.fewshot_gallery localize --selection "$REPO_ROOT/$FEWSHOT_SELECTION" \
    --demos "$DEMOS" --output "$L/fewshot" || die "few-shot references"

stamp "2. Qwen judge (vLLM server + client)"
LABEL_DIR=$L/stride4/judge/labels_v3_fewshot
if ! done_marker "$LABEL_DIR"; then
  mkdir -p "$LABEL_DIR"
  platform_env; reset_gpu_masks
  port=$((20000 + RANDOM % 20000))
  version=$("$PY_VLLM" -c 'import vllm, torch, transformers; print(f"vllm {vllm.__version__} torch {torch.__version__} transformers {transformers.__version__}")')
  export VLLM_CACHE_ROOT=$TMP_ROOT/vllm
  "$PY_VLLM" -m vllm.entrypoints.openai.api_server --model "$QWEN" --served-model-name qwen3.8-27b --host 127.0.0.1 --port "$port" \
      --tensor-parallel-size 4 --dtype bfloat16 --max-model-len 32768 --gpu-memory-utilization 0.90 \
      --limit-mm-per-prompt '{"image": 18, "video": 0}' --max-logprobs 20 --seed 0 > "$L/vllm-server.log" 2>&1 &
  server=$!
  "$PY_VLLM" -m star.labels.judge --frames "$L/stride4/judge/frames_wrist.jsonl" --output "$LABEL_DIR" \
      --server "http://127.0.0.1:$port/v1" --wait-ready 1800 --server-pid "$server" --fewshot "$L/fewshot/fewshot_selection.json" \
      --revision "$QWEN_REVISION" --model-name "$QWEN" --engine "$version tp=4" --seed 0 --resize 512 --max-new-tokens 4096 \
      --reasoning-effort medium --concurrency 96
  status=$?
  kill "$server" 2>/dev/null; wait "$server" 2>/dev/null
  [[ $status == 0 ]] || die "judge failed (see $L/vllm-server.log)"
  mark_done "$LABEL_DIR"
fi

stamp "3. merge, monotone relabelling, dense labels (CPU)"
[[ -s "$L/stride4/labeled.jsonl" ]] || star labels.merge --rows "$L/stride4/rows.jsonl" --labels "$LABEL_DIR" --output "$L/stride4" || die merge
[[ -s "$L/stride4/labeled_monotone.jsonl" ]] || star labels.monotone "$L/stride4" --sandwich-max-run 2 || die monotone
[[ -s "$L/${EPISODE_PREFIX}_dense/dense_labeled.jsonl" ]] || star labels.dense --frames "$L/frames.jsonl" --labels "$L/stride4/labeled_monotone.jsonl" \
    --output "$L/${EPISODE_PREFIX}_dense" || die dense
stamp "labels ready: $L/${EPISODE_PREFIX}_dense/dense_labeled.jsonl (set LABELS to it in configs/cluster.env)"
