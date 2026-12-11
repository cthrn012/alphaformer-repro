#!/bin/bash
# FinD3 with the authors' settings (scripts/FinD3_nasdaq.sh; note the released script
# sets market=NYSE, so we pass the market explicitly). Run from the repo root:
#   GPU=0 bash tools/find3_run.sh NASDAQ                  # 3 runs, 50 epochs (paper)
#   GPU=0 EPOCHS=1 ITR=1 bash tools/find3_run.sh NASDAQ   # quick timing check
#   GPU=0 bash tools/find3_run.sh SP500                   # our S&P 500 data
#   GPU=0 SCALING=train bash tools/find3_run.sh NASDAQ    # leak-free scaling (find3_prep.py --scaling train)
#   GPU=0 VARIANT=test2019 SEED=0 ITR=1 bash tools/find3_run.sh SP500   # rolling window (find3_rolling.sh)
#   TOPO=1 ... bash tools/find3_run.sh SP500   # zigzag-topology hypergraphs replace the prior + EHA
#     (TOPO_FILE, default data/topology/<market>_zigzag.pkl from tools/topology_hypergraphs.py;
#      TOPO_PARTS=both|edges|image for ablations; %V in TOPO_FILE becomes VARIANT, e.g.
#      TOPO_FILE=data/topology/sp500_static_%V.pkl; TOPO_TAG names the runs, default topo)
#   TOPO_MODE=global|sliding|both: CNN topology encoder (models/topo_hg.py; TOPO_FILE from
#     tools/topology_hypergraphs.py --sliding 5); name the runs with TOPO_TAG
#   TARGET_DAYS=5 ... bash tools/find3_run.sh SP500   # train on the 5-day return (runs tagged _t5)
#   GPU=0 SEED=0 ITR=1 bash tools/find3_run.sh SEMI   # sector universes SEMI|SOFT|HARD|UTIL
#     (find3_prep_sp500.py --sectors; runs tagged _s<SEED>; see tools/find3_sectors.sh)
#   SOURCE=crsp ... bash tools/find3_run.sh SEMI   # point-in-time universe data/find3/SEMI_crsp
#     (find3_prep_sp500.py --sectors --source crsp; runs tagged SEMI_crsp_...)
#   GPU=0 HORIZON=1 SEED=0 ITR=1 BATCH=64 bash tools/find3_run.sh SEMIS5M   # 5-min semis, 1 bar ahead
#   (25x more samples than daily data, so a larger batch: same cost per batch, fewer batches)
# The authors' script repeats one seed (ITR runs with seed 2025). For the semis runs,
# start one process per seed (SEED=0,1,2) with ITR=1 instead.
# Only GPUs 0 and 1 are ours on the lab server.
set -euo pipefail
MARKET=${1:-NASDAQ}
GPU=${GPU:-0}
EPOCHS=${EPOCHS:-50}
ITR=${ITR:-3}
SEED=${SEED:-2025}
HORIZON=${HORIZON:-0}
TARGET_DAYS=${TARGET_DAYS:-0}   # daily: predict the return over the next N days (0: next day)
SCALING=${SCALING:-rsr}
VARIANT=${VARIANT:-}
TOPO=${TOPO:-}
DATA_DIR=${DATA_DIR:-$PWD/data}
if [ "$MARKET" = NYSE ]; then E_LAYERS=1; BATCH=${BATCH:-1}; else E_LAYERS=2; BATCH=${BATCH:-8}; fi
# NASDAQ/NYSE from tools/find3_prep.py; SP500 from tools/find3_prep_sp500.py;
# SEMIS5M from tools/find3_prep_semis.py (intraday: needs HORIZON = bars ahead, 1/3/12)
case "$MARKET" in
  SP500|SEMIS5M|SEMI|SOFT|HARD|UTIL) ROOT_PATH=$DATA_DIR/find3/$MARKET ;;
  *) ROOT_PATH=$DATA_DIR/find3/NASDAQ_NYSE ;;
esac
SOURCE=${SOURCE:-yahoo}
if [ "$SOURCE" = crsp ]; then ROOT_PATH=${ROOT_PATH}_crsp; fi
if [ "$SCALING" = train ]; then ROOT_PATH=${ROOT_PATH}_leakfree; fi
# another data folder of the same market, e.g. SP500_test2019 from find3_rolling_prep.sh
if [ -n "$VARIANT" ]; then ROOT_PATH=${ROOT_PATH}_${VARIANT}; fi
if [ "$MARKET" = SEMIS5M ] && [ "$HORIZON" -lt 1 ]; then
  echo "SEMIS5M needs HORIZON=1, 3 or 12 (bars of 5 minutes)" >&2; exit 1
fi
TAG=$MARKET; [ "$SOURCE" = crsp ] && TAG=${MARKET}_crsp
[ "$HORIZON" -gt 0 ] && TAG=${MARKET}_h${HORIZON}_s${SEED}
if [ -n "$TOPO" ]; then
  TOPO_FILE=${TOPO_FILE:-$DATA_DIR/topology/$(echo "$MARKET" | tr 'A-Z' 'a-z')_zigzag.pkl}
  TOPO_FILE=${TOPO_FILE//%V/$VARIANT}
  case "$TOPO_FILE" in /*) ;; *) TOPO_FILE=$PWD/$TOPO_FILE ;; esac   # run.py runs in third_party/FinD3
  TOPO_PARTS=${TOPO_PARTS:-both}
  [ -f "$TOPO_FILE" ] || { echo "missing $TOPO_FILE" >&2; exit 1; }
  TOPO_MODE=${TOPO_MODE:-flat}   # flat | global | sliding | both (CNN modes need a --sliding 5 file)
  EXTRA_TOPO="--topo_file $TOPO_FILE --topo_parts $TOPO_PARTS --topo_mode $TOPO_MODE"
  TAG=${TAG}_${TOPO_TAG:-topo}; [ "$TOPO_PARTS" != both ] && TAG=${TAG}${TOPO_PARTS}
else EXTRA_TOPO=""; fi
[ "$SCALING" = train ] && TAG=${TAG}_leakfree
[ "$TARGET_DAYS" -gt 0 ] && TAG=${TAG}_t${TARGET_DAYS}
[ -n "$VARIANT" ] && TAG=${TAG}_${VARIANT}_s${SEED}
case "$MARKET" in SEMI|SOFT|HARD|UTIL) TAG=${TAG}_s${SEED} ;; esac
# Intraday runs: the per-epoch test loss is only printed and costs a third of an epoch.
EXTRA=""; [ "$HORIZON" -gt 0 ] && EXTRA="--skip_test_loss"
# Several runs share the server's CPUs; FinD3's scan is CPU-bound on small models.
export OMP_NUM_THREADS=${THREADS:-2} MKL_NUM_THREADS=${THREADS:-2}
OUT=$PWD/runs/find3_${TAG}_$(date +%Y%m%dT%H%M%S)
mkdir -p "$OUT"

cd third_party/FinD3
CUDA_VISIBLE_DEVICES=$GPU ../../.venv-find3/bin/python -u run.py --graph \
  --task_name long_term_forecast --seed $SEED --is_training 1 \
  --root_path "$ROOT_PATH" --data_path stock_sup/2013-01-01 \
  --enc_in 5 --dec_in 5 --c_out 5 --model_id ${TAG} --model FinD3 --data NASDAQ \
  --target Close --features MS --seq_len 120 --label_len 0 --pred_len 1 --horizon $HORIZON --target_days $TARGET_DAYS $EXTRA $EXTRA_TOPO \
  --e_layers $E_LAYERS --d_layers 1 --factor 1 --des final --itr $ITR \
  --d_model 24 --patch_len 8 --stride 8 --dropout 0.3 --VPT_mode 0 --ATSP_solver SA \
  --train_epochs $EPOCHS --patience 10 --batch_size $BATCH --learning_rate 0.00015 \
  --gpu 0 --alpha 9 --gum_bais 5 --n_heads 4 --hidden_dim 48 --loss rank --market $MARKET \
  --decomp 1 --kernel_size 15 --k 10 --ltedge ${LTEDGE:-2048} --share_emb 1 \
  --checkpoints "$OUT/checkpoints" --results "$OUT/results" 2>&1 | tee "$OUT/stdout.log"
