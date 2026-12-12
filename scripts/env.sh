# Sourced by every script: paths, interpreters, recipe and GPU helpers. Not executable on its own.
set -uo pipefail

if [[ -z "${REPO_ROOT:-}" ]]; then   # under sbatch the script runs from a spool copy: fall back to the submit directory
  REPO_ROOT=$(git -C "${SLURM_SUBMIT_DIR:-$(dirname "${BASH_SOURCE[0]}")}" rev-parse --show-toplevel 2>/dev/null) \
    || REPO_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
fi
export REPO_ROOT
[[ -f "$REPO_ROOT/configs/cluster.env" ]] || { echo "Missing $REPO_ROOT/configs/cluster.env (copy configs/cluster.env.example)" >&2; exit 2; }
set -a
source "$REPO_ROOT/configs/cluster.env"
SUITE=${SUITE:-libero_10}
[[ -f "$REPO_ROOT/configs/suites/$SUITE.env" ]] || { echo "Unknown SUITE=$SUITE (configs/suites/)" >&2; exit 2; }
source "$REPO_ROOT/configs/suites/$SUITE.env"
source "$REPO_ROOT/configs/recipe.env"
[[ "${SMOKE:-0}" == 1 ]] && source "$REPO_ROOT/configs/smoke.env"
set +a
: "${PLATFORM:?}" "${ARTIFACTS:?}" "${RUNS_ROOT:?}" "${PY_TRAIN:?}"
PY_SIM=${PY_SIM:-$PY_TRAIN}
export SOURCE_DIR=${SOURCE_DIR:-$REPO_ROOT/build/source}
export STAR_DATASETS=${STAR_DATASETS:-$ARTIFACTS/datasets}
export STAR_SUITE=$SUITE                     # read by star.tasks
export DEMOS=$STAR_DATASETS/LIBERO-Cosmos-Policy/success_only/$DEMO_DIR
export T5_PKL=$STAR_DATASETS/LIBERO-Cosmos-Policy/success_only/t5_embeddings.pkl
export VIDEO_CHECKPOINT=${VIDEO_CHECKPOINT:-$ARTIFACTS/video2world/model-480p-16fps.pt}
export REFERENCE_MODEL_PT=${REFERENCE_MODEL_PT:-$ARTIFACTS/weights/reference/model.pt}   # key-set reference of the evaluator format
export SUITE_ROOT=$RUNS_ROOT/$SUITE        # every output of this suite: labels/, base/, stage1..4/
export LABELS=${LABELS:-$SUITE_ROOT/labels/${EPISODE_PREFIX}_dense/dense_labeled.jsonl}
export PYTHONPATH="$SOURCE_DIR:$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4
export WANDB_MODE=${WANDB_MODE:-offline}
TMP_ROOT=${TMPDIR:-/tmp}/star-${SLURM_JOB_ID:-$$}
mkdir -p "$TMP_ROOT"

stamp() { echo "[$(date -u +%FT%TZ)] $*"; }
die() { echo "ERROR: $*" >&2; exit 1; }
need() { local f; for f in "$@"; do [[ -s "$f" ]] || die "missing input $f"; done; }
done_marker() { [[ -e "$1/DONE" ]]; }
mark_done() { date -u +%FT%TZ > "$1/DONE"; }
star() { "$PY_TRAIN" -m "star.$1" "${@:2}"; }            # python -m star.<module> with the training interpreter
star_sim() { "$PY_SIM" -m "star.$1" "${@:2}"; }          # ... with the simulator interpreter
# every multi-GPU launch is preceded by a bounded GPU check: a wedged device fails here in minutes instead of hanging the job
torchrun_star() { gpu_preflight "$GPUS" && "$PY_TRAIN" -m torch.distributed.run --standalone --nnodes=1 --nproc-per-node="$GPUS" --max-restarts=0 -m "star.$1" "${@:2}"; }

# ---- GPUs. ALLOC_CUDA_DEVICES = the scheduler's list, so pin_gpu k selects the k-th ALLOCATED device.
ALLOC_CUDA_DEVICES=${ALLOC_CUDA_DEVICES:-${CUDA_VISIBLE_DEVICES:-}}
platform_env() {
  if [[ "$PLATFORM" == rocm ]]; then
    export FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE MIOPEN_FIND_MODE=FAST PYTORCH_HIP_ALLOC_CONF=expandable_segments:True
    export MIOPEN_USER_DB_PATH=$TMP_ROOT/miopen MIOPEN_CUSTOM_CACHE_DIR=$TMP_ROOT/miopen
    mkdir -p "$MIOPEN_USER_DB_PATH"
  else
    export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
  fi
}
reset_gpu_masks() {   # every allocated GPU visible
  if [[ "$PLATFORM" == cuda ]]; then
    unset HIP_VISIBLE_DEVICES
    if [[ -n "$ALLOC_CUDA_DEVICES" ]]; then export CUDA_VISIBLE_DEVICES=$ALLOC_CUDA_DEVICES; else unset CUDA_VISIBLE_DEVICES; fi
  else
    unset CUDA_VISIBLE_DEVICES HIP_VISIBLE_DEVICES   # ROCR_VISIBLE_DEVICES (the scheduler's mask) stays
  fi
}
pin_gpu() {   # pin this subshell to the k-th allocated GPU
  if [[ "$PLATFORM" == cuda ]]; then
    if [[ -n "$ALLOC_CUDA_DEVICES" ]]; then
      local -a alloc; IFS=, read -ra alloc <<<"$ALLOC_CUDA_DEVICES"; export CUDA_VISIBLE_DEVICES=${alloc[$1]}
    else
      export CUDA_VISIBLE_DEVICES=$1
    fi
  else
    export HIP_VISIBLE_DEVICES=$1; unset CUDA_VISIBLE_DEVICES
  fi
}
gpu_preflight() {   # $1 = expected GPU count: a context and a backward pass on every device
  platform_env; reset_gpu_masks
  if [[ "$PLATFORM" == rocm ]]; then
    "$PY_TRAIN" -c 'import os; os.close(os.open("/dev/kfd", os.O_RDWR))' || die "no /dev/kfd access on ${HOSTNAME:-?}"
  fi
  timeout 300 "$PY_TRAIN" - "$1" <<'PY' || die "GPU preflight failed or timed out (300 s) on ${HOSTNAME:-?}"
import sys, torch
n = int(sys.argv[1])
assert torch.cuda.device_count() == n, f"expected {n} GPUs, torch sees {torch.cuda.device_count()}"
for d in range(n):
    x = torch.randn(32, 32, device=f"cuda:{d}", requires_grad=True)
    (x @ x.T).mean().backward()
    assert torch.isfinite(x.grad).all()
print(f"[gpu] {n} x {torch.cuda.get_device_name(0)} OK", flush=True)
PY
}
verify_source() { "$PY_TRAIN" "$REPO_ROOT/tools/build_source.py" --verify-only --out "$SOURCE_DIR" || die "build/source is not the pinned patched tree"; }

# Per-GPU environment of a simulator process (rollouts, evaluation): own LIBERO config and caches.
sim_env() {   # $1 = GPU index
  local rt=$TMP_ROOT/sim-$1
  mkdir -p "$rt/libero"
  pin_gpu "$1"
  export LIBERO_CONFIG_PATH=$rt/libero MUJOCO_GL=${MUJOCO_GL:-egl} PYOPENGL_PLATFORM=${PYOPENGL_PLATFORM:-${MUJOCO_GL:-egl}}
  [[ "$PLATFORM" == rocm ]] && export MIOPEN_USER_DB_PATH=$rt/miopen MIOPEN_CUSTOM_CACHE_DIR=$rt/miopen && mkdir -p "$rt/miopen"
  printf 'n\n' | "$PY_SIM" -c 'import libero.libero' >/dev/null 2>&1 || true   # writes the LIBERO config on first import
}

# Run "$@" once per GPU in parallel; the command sees GPU index in $GPU. Fails if any fails.
per_gpu() {   # $1 = log prefix, rest = command (evaluated with GPU set)
  local prefix=$1; shift
  local pids=() gpu status=0
  for ((gpu=0; gpu<GPUS; gpu++)); do
    ( GPU=$gpu; sim_env "$gpu"; eval "$@" ) > "${prefix}_gpu${gpu}.log" 2>&1 &
    pids+=($!)
  done
  for pid in "${pids[@]}"; do wait "$pid" || status=1; done
  return $status
}
