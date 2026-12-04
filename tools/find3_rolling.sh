#!/bin/bash
# Run FinD3 on every rolling S&P 500 window (tools/find3_rolling_prep.sh) with seeds 0, 1, 2,
# one run at a time per GPU. Seed 0 of every year first, so a first pass over all years
# finishes early. Runs that already finished (a Test preformance line) are skipped, so the
# script can be restarted. Run from the repo root on the lab server:
#   nohup bash tools/find3_rolling.sh > ~/find3_rolling.out 2>&1 &
#   GPUS="0 1" SEEDS="0 1 2" YEARS="2015 2016 ..." bash tools/find3_rolling.sh
#   TOPO=1 nohup bash tools/find3_rolling.sh > ~/find3_rolling_topo.out 2>&1 &   # topology hypergraphs
#   TARGET_DAYS=5 ... bash tools/find3_rolling.sh   # 5-day return target (runs find3_SP500[_topo]_t5_test*)
#   (ablations: TOPO_PARTS, TOPO_FILE with %V, TOPO_TAG; see tools/find3_ablations.sh)
set -uo pipefail
GPUS=${GPUS:-"0 1"}
SEEDS=${SEEDS:-"0 1 2"}
YEARS=${YEARS:-$(ls -d data/find3/SP500_test* | sed 's/.*_test//' | sort -n | tr '\n' ' ')}
TOPO=${TOPO:-}
TOPO_TAG=${TOPO_TAG:-topo}
TOPO_PARTS=${TOPO_PARTS:-both}
TARGET_DAYS=${TARGET_DAYS:-0}
NAME=SP500
if [ -n "$TOPO" ]; then NAME=${NAME}_${TOPO_TAG}; [ "$TOPO_PARTS" != both ] && NAME=${NAME}${TOPO_PARTS}; fi
[ "$TARGET_DAYS" -gt 0 ] && NAME=${NAME}_t${TARGET_DAYS}
export TOPO_FILE TOPO_TAG TOPO_PARTS TARGET_DAYS
jobs_list=()
for s in $SEEDS; do for y in $YEARS; do jobs_list+=("$y $s"); done; done
done_already() {   # finished run for this year and seed?
  grep -aqs "Test preformance" runs/find3_${NAME}_test$1_s$2_*/stdout.log
}
worker() {   # GPU, then every n-th job
  local gpu=$1 offset=$2 n=$3 i=0
  for job in "${jobs_list[@]}"; do
    if [ $((i % n)) -eq "$offset" ]; then
      set -- $job
      if done_already "$1" "$2"; then echo "skip $1 seed $2 (done)"
      else
        echo "$(date +%H:%M) GPU $gpu: test year $1, seed $2"
        GPU=$gpu VARIANT=test$1 SEED=$2 ITR=1 TOPO=$TOPO bash tools/find3_run.sh SP500 > /dev/null 2>&1
      fi
    fi
    i=$((i + 1))
  done
}
n=$(echo $GPUS | wc -w); k=0
for g in $GPUS; do worker "$g" "$k" "$n" & k=$((k + 1)); sleep 2; done
wait
echo "$(date +%H:%M) all windows done"
