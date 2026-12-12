#!/usr/bin/env bash
# Submit the pipeline of the active suite (SUITE, default libero_10) to Slurm as a dependency chain (each job starts after the
# previous one succeeded). Example: SUITE=libero_goal scripts/submit.sh all
#
#   scripts/submit.sh labels                 phase labels (4 GPUs)
#   scripts/submit.sh base                   base data -> train 0-1000 -> resume 1000-1500 -> eval
#   scripts/submit.sh stages [FIRST [LAST]]  continual stages FIRST..LAST (default 1..4), one whole-node job each
#   scripts/submit.sh all                    base + stages 1-4
# Extra sbatch flags (partition, account, qos, --exclude ...) come from SBATCH_ARGS in configs/cluster.env; a leading
# DEPENDENCY=afterok:<id> chains the first job after an existing one. Logs: $RUNS_ROOT/logs/.
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
mkdir -p "$RUNS_ROOT/logs"
last=${DEPENDENCY:-}

job() {   # $1 name, $2 GPUs, $3 time limit, rest = script and its arguments
  local name=$1 gpus=$2 time=$3; shift 3
  local id
  id=$(sbatch --parsable --job-name="star-$SUITE-$name" --nodes=1 --ntasks=1 --gpus-per-node="$gpus" --cpus-per-task=$((gpus * 8)) \
        --mem=$((gpus > 1 ? 480 : 96))G --time="$time" --output="$RUNS_ROOT/logs/%x-%j.log" --export=ALL,REPO_ROOT="$REPO_ROOT" \
        ${last:+--dependency=$last} ${SBATCH_ARGS:-} --wrap "bash $*") || die "sbatch refused $name"
  echo "$name: job $id${last:+ ($last)}"
  last=afterok:$id
}

base_chain() {
  job base-data 1 04:00:00 "$REPO_ROOT/scripts/base.sh" data
  job base-train "$GPUS" 3-00:00:00 "$REPO_ROOT/scripts/base.sh" train
  job base-resume "$GPUS" 2-00:00:00 "$REPO_ROOT/scripts/base.sh" resume
  job base-eval "$GPUS" 12:00:00 "$REPO_ROOT/scripts/base.sh" eval
}
stage_chain() {
  local k
  for ((k=${1:-1}; k<=${2:-4}; k++)); do job "stage$k" "$GPUS" 3-00:00:00 "$REPO_ROOT/scripts/stage.sh" "$k"; done
}

case "${1:-}" in
  labels) job labels 4 16:00:00 "$REPO_ROOT/scripts/labels.sh" ;;
  base) base_chain ;;
  stages) stage_chain "${2:-1}" "${3:-4}" ;;
  all) base_chain; stage_chain 1 4 ;;
  *) sed -n '2,9p' "$0"; exit 2 ;;
esac
