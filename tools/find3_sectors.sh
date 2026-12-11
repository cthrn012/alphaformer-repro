#!/bin/bash
# FinD3 and ZigHGNN on the four sector universes (data/find3/{SEMI,SOFT,HARD,UTIL}, built by
# tools/find3_prep_sp500.py --sectors; protocol in paper/data_protocol.md), seeds 0 1 2,
# one run at a time per GPU. Runs that already finished (a Test preformance line) are
# skipped, so the script can be restarted. Run from the repo root on the lab server:
#   nohup bash tools/find3_sectors.sh > ~/find3_sectors.out 2>&1 &
#   GPUS="0 1" SEEDS="0" SECTORS="SEMI" MODELS="find3 zig_mean" bash tools/find3_sectors.sh
#   SOURCE=crsp nohup bash tools/find3_sectors.sh > ~/find3_sectors_crsp.out 2>&1 &
#     point-in-time universes (tools/wrds_sectors.py, find3_prep_sp500.py --sectors --source crsp,
#     topology_hypergraphs.py --source crsp); data/find3/<SECTOR>_crsp, runs find3_<SECTOR>_crsp_...
# Models:
#   find3      FinD3 with its prior hypergraph and EHA (the baseline)
#   zig_mean   ZigHGNN, topology from market-removed returns (--residual mean, mutual k-NN, k = 2)
#   zig_none   ZigHGNN, topology from raw returns (ablation: no market removal)
#   zig_mean_global | zig_mean_sliding | zig_mean_both
#              ZigHGNN (mean residual) with the CNN topology encoder: whole-window image (30 x 30)
#              -> CNN -> ExpandMLP to 15 patches; per-patch 5-patch sliding images (10 x 10) -> CNN;
#              or both, each read by a GRU over the 15 patches (models/topo_hg.py)
# Topology files: data/topology/<sector>_zigzag_<residual>_mutual-knn_k2[_sw5].pkl
# (tools/topology_hypergraphs.py --market <SECTOR> --residual <residual> --k 2 [--sliding 5]).
# Runs land in runs/find3_<SECTOR>[_zig_<residual>]_s<seed>_<time>/; score with
# tools/score_find3_daily.py. Only GPUs 0 and 1 are ours on the lab server.
set -uo pipefail
GPUS=${GPUS:-"0 1"}
SEEDS=${SEEDS:-"0 1 2"}
SECTORS=${SECTORS:-"SEMI SOFT HARD UTIL"}
MODELS=${MODELS:-"find3 zig_mean zig_none"}
SOURCE=${SOURCE:-yahoo}
SFX=""; [ "$SOURCE" = crsp ] && SFX=_crsp
export SOURCE
jobs_list=()
for s in $SEEDS; do for sec in $SECTORS; do for m in $MODELS; do jobs_list+=("$sec $m $s"); done; done; done
tag_of() {   # run tag find3_run.sh will use
  if [ "$2" = find3 ]; then echo "$1${SFX}_s$3"; else echo "$1${SFX}_$2_s$3"; fi
}
done_already() { grep -aqs "Test preformance" runs/find3_$(tag_of "$@")_*/stdout.log; }
run_one() {   # sector model seed gpu
  local sec=$1 model=$2 seed=$3 gpu=$4
  if [ "$model" = find3 ]; then
    GPU=$gpu SEED=$seed ITR=1 bash tools/find3_run.sh "$sec"
  else
    local spec=${model#zig_} low=$(echo "$sec" | tr 'A-Z' 'a-z')$SFX
    local res=${spec%%_*} mode=flat file
    [ "$spec" != "$res" ] && mode=${spec#*_}
    file=data/topology/${low}_zigzag_${res}_mutual-knn_k2.pkl
    [ "$mode" != flat ] && file=data/topology/${low}_zigzag_${res}_mutual-knn_k2_sw5.pkl
    GPU=$gpu SEED=$seed ITR=1 TOPO=1 TOPO_TAG=$model TOPO_MODE=$mode TOPO_FILE=$file \
      bash tools/find3_run.sh "$sec"
  fi
}
worker() {   # GPU, then every n-th job
  local gpu=$1 offset=$2 n=$3 i=0
  for job in "${jobs_list[@]}"; do
    if [ $((i % n)) -eq "$offset" ]; then
      set -- $job
      if done_already "$1" "$2" "$3"; then echo "skip $1 $2 seed $3 (done)"
      else
        echo "$(date +%H:%M) GPU $gpu: $1 $2 seed $3"
        run_one "$1" "$2" "$3" "$gpu" > /dev/null 2>&1 || echo "$(date +%H:%M) FAILED $1 $2 seed $3"
      fi
    fi
    i=$((i + 1))
  done
}
for sec in $SECTORS; do
  [ -d data/find3/$sec$SFX ] || { echo "missing data/find3/$sec$SFX (unzip sectors_find3_format.zip into data/find3, or find3_prep_sp500.py --sectors --source crsp)" >&2; exit 1; }
done
n=$(echo $GPUS | wc -w); k=0
for g in $GPUS; do worker "$g" "$k" "$n" & k=$((k + 1)); sleep 2; done
wait
echo "$(date +%H:%M) all sector runs done"
