#!/bin/bash
# FinD3 with the authors' settings (scripts/FinD3_nasdaq.sh; note the released script
# sets market=NYSE, so we pass the market explicitly). Run from the repo root:
#   GPU=0 bash tools/find3_run.sh NASDAQ            # 3 runs, 50 epochs (paper)
#   GPU=0 EPOCHS=1 ITR=1 bash tools/find3_run.sh NASDAQ   # quick timing check
#   GPU=0 bash tools/find3_run.sh SP500             # our S&P 500 data
# Only GPUs 0 and 1 are ours on the lab server.
set -euo pipefail
MARKET=${1:-NASDAQ}
GPU=${GPU:-0}
EPOCHS=${EPOCHS:-50}
ITR=${ITR:-3}
DATA_DIR=${DATA_DIR:-$PWD/data}
OUT=$PWD/runs/find3_${MARKET}_$(date +%Y%m%dT%H%M%S)
mkdir -p "$OUT"
if [ "$MARKET" = NYSE ]; then E_LAYERS=1; BATCH=1; else E_LAYERS=2; BATCH=8; fi
# NASDAQ/NYSE from tools/find3_prep.py; SP500 from tools/find3_prep_sp500.py (NASDAQ settings)
if [ "$MARKET" = SP500 ]; then ROOT_PATH=$DATA_DIR/find3/SP500; else ROOT_PATH=$DATA_DIR/find3/NASDAQ_NYSE; fi

cd third_party/FinD3
CUDA_VISIBLE_DEVICES=$GPU ../../.venv-find3/bin/python -u run.py --graph \
  --task_name long_term_forecast --seed 2025 --is_training 1 \
  --root_path "$ROOT_PATH" --data_path stock_sup/2013-01-01 \
  --enc_in 5 --dec_in 5 --c_out 5 --model_id ${MARKET} --model FinD3 --data NASDAQ \
  --target Close --features MS --seq_len 120 --label_len 0 --pred_len 1 \
  --e_layers $E_LAYERS --d_layers 1 --factor 1 --des final --itr $ITR \
  --d_model 24 --patch_len 8 --stride 8 --dropout 0.3 --VPT_mode 0 --ATSP_solver SA \
  --train_epochs $EPOCHS --patience 10 --batch_size $BATCH --learning_rate 0.00015 \
  --gpu 0 --alpha 9 --gum_bais 5 --n_heads 4 --hidden_dim 48 --loss rank --market $MARKET \
  --decomp 1 --kernel_size 15 --k 10 --ltedge 2048 --share_emb 1 \
  --checkpoints "$OUT/checkpoints" --results "$OUT/results" 2>&1 | tee "$OUT/stdout.log"
