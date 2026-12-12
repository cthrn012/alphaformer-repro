#!/bin/bash
# Validation-year predictions for finished FinD3 / ZigHGNN runs, from their saved checkpoints
# (no retraining): writes results/<setting>/pred_val.npy next to pred.npy, which
#   tools/score_find3_daily.py ... --pool-seeds --val
# uses to choose the ZigHGNN variant per sector on 2024 instead of on the test year.
# Run from the repo root on the lab server (only GPUs 0 and 1 are ours):
#   nohup bash tools/find3_val_preds.sh "runs/find3_SEMI_*" "runs/find3_SOFT_*" "runs/find3_HARD_*" "runs/find3_UTIL_*" > ~/find3_val.out 2>&1 &
# Runs that already have pred_val.npy are skipped. GPUS="0 1" splits the runs over the two GPUs.
set -uo pipefail
GPUS=${GPUS:-"0 1"}
[ $# -gt 0 ] || { echo "give run folder patterns, e.g. \"runs/find3_SEMI_*\"" >&2; exit 1; }
files=()
for pattern in "$@"; do
  for f in $pattern/results/*/args.txt; do
    [ -f "$f" ] && [ -f "$(dirname "$f")/checkpoint.pth" ] && [ ! -f "$(dirname "$f")/pred_val.npy" ] && files+=("$f")
  done
done
echo "${#files[@]} runs need validation predictions"
export OMP_NUM_THREADS=${THREADS:-2} MKL_NUM_THREADS=${THREADS:-2}
worker() {   # gpu offset n
  local i=0
  for f in "${files[@]}"; do
    if [ $((i % $3)) -eq "$2" ]; then
      (cd third_party/FinD3 && CUDA_VISIBLE_DEVICES=$1 ../../.venv-find3/bin/python -u run.py \
         --is_training 0 --pred_split val --from_args "$PWD/../../$f" > "$(dirname "$PWD/../../$f")/val.log" 2>&1) \
        && echo "done $f" || echo "FAILED $f (see $(dirname "$f")/val.log)"
    fi
    i=$((i + 1))
  done
}
n=$(echo $GPUS | wc -w); k=0
for g in $GPUS; do worker "$g" "$k" "$n" & k=$((k + 1)); done
wait
echo "all validation predictions done"
