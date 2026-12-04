#!/bin/bash
# ZigHGNN ablations over the rolling S&P 500 windows (seed 0 by default), started after the
# main rolling queues (tools/find3_rolling.sh, FinD3 and ZigHGNN) have finished:
#   A  topology hypergraph only      TOPO_PARTS=edges                   runs find3_SP500_topoedges_*
#   B  topology vector only          TOPO_PARTS=image                   runs find3_SP500_topoimage_*
#   C  FinD3's similarity + industry hyperedges in the same module (no topology)
#      TOPO_FILE=data/topology/sp500_static_%V.pkl TOPO_PARTS=edges    runs find3_SP500_staticedges_*
# Needs data/topology/sp500_zigzag.pkl and sp500_static_test*.pkl (tools/static_topo_files.py).
#   nohup bash tools/find3_ablations.sh > ~/find3_ablations.out 2>&1 &
#   SEEDS="0 1 2" nohup bash tools/find3_ablations.sh > ~/find3_ablations.out 2>&1 &
set -uo pipefail
export SEEDS=${SEEDS:-0}
while pgrep -f "[f]ind3_rolling.sh" > /dev/null; do sleep 120; done   # [f]: do not match this loop
echo "$(date +%H:%M) main rolling runs done; starting ablations (seeds: $SEEDS)"
TOPO=1 TOPO_PARTS=edges bash tools/find3_rolling.sh
TOPO=1 TOPO_PARTS=image bash tools/find3_rolling.sh
TOPO=1 TOPO_PARTS=edges TOPO_TAG=static TOPO_FILE=data/topology/sp500_static_%V.pkl bash tools/find3_rolling.sh
echo "$(date +%H:%M) ablations done"
