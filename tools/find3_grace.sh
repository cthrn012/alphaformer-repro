#!/bin/bash
# Faster-forgetting ZigHGNN and the random-groups control on the rolling S&P 500 windows,
# started once the main rolling queues and tools/find3_ablations.sh have finished.
#   m4g4    hyperedges from edges with a run of >= 4 patches that ended <= 4 patches ago
#           (tools/topology_hypergraphs.py --min-patches 4 --grace 4)   runs find3_SP500_m4g4_*
#   random  random groups with the zigzag sizes, hypergraph only         runs find3_SP500_randomedges_*
# Needs data/topology/sp500_zigzag_m4g4.pkl and sp500_random.pkl (tools/random_topo_file.py).
#   SEEDS=0 nohup bash tools/find3_grace.sh > ~/find3_grace.out 2>&1 &
set -uo pipefail
export SEEDS=${SEEDS:-0}
while pgrep -f "[f]ind3_rolling.sh|[f]ind3_ablations.sh" > /dev/null; do sleep 120; done
echo "$(date +%H:%M) earlier queues done; starting m4g4 and random (seeds: $SEEDS)"
TOPO=1 TOPO_TAG=m4g4 TOPO_FILE=data/topology/sp500_zigzag_m4g4.pkl bash tools/find3_rolling.sh
TOPO=1 TOPO_PARTS=edges TOPO_TAG=random TOPO_FILE=data/topology/sp500_random.pkl bash tools/find3_rolling.sh
echo "$(date +%H:%M) m4g4 and random done"
