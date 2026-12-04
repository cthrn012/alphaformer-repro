#!/bin/bash
# One-time FinD3 setup on a CUDA machine (the lab server). Run from the repo root:
#   bash tools/find3_setup.sh
# 1. FinD3 code at the commit we tested, plus patches/find3.patch (fixes for the
#    public release: missing modules, wrong import path, hard-coded sizes).
# 2. The public NASDAQ/NYSE data (Feng et al., RSR), about 1.6 GB, into $DATA_DIR.
# 3. A Python env with CUDA PyTorch and mamba-ssm. Versions are pinned to ones with
#    prebuilt mamba-ssm / causal-conv1d wheels (torch 2.4, CUDA 12): building them
#    from source fails when the system nvcc (13.x on the lab server) differs from torch's CUDA.
# 4. FinD3's input folder and hypergraph (tools/find3_prep.py).
set -euo pipefail
DATA_DIR=${DATA_DIR:-$PWD/data}
FIND3_COMMIT=4ba197ebaaee22b3b7815a1b7adf1b233ae1e67d

if [ ! -d third_party/FinD3/.git ]; then
  git clone https://github.com/decisionintelligence/FinD3.git third_party/FinD3
  git -C third_party/FinD3 checkout -q $FIND3_COMMIT
  git -C third_party/FinD3 apply ../../patches/find3.patch
fi

mkdir -p "$DATA_DIR"
if [ ! -d "$DATA_DIR/rsr" ]; then
  git clone --depth 1 https://github.com/fulifeng/Temporal_Relational_Stock_Ranking.git "$DATA_DIR/rsr"
  tar -xzf "$DATA_DIR/rsr/data/relation.tar.gz" -C "$DATA_DIR/rsr"
fi

if [ ! -x .venv-find3/bin/python ]; then
  python3 -m venv .venv-find3
  .venv-find3/bin/pip install -q --upgrade pip wheel packaging ninja
  .venv-find3/bin/pip install -q torch==2.4.0
  .venv-find3/bin/pip install -q "numpy<2" "pandas==1.5.3" scikit-learn scipy matplotlib tqdm \
    einops thop fastdtw torch_geometric patool
  .venv-find3/bin/pip install -q --no-build-isolation causal-conv1d==1.4.0 mamba-ssm==2.2.2
fi
.venv-find3/bin/python -c "import torch, mamba_ssm, selective_scan_cuda; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"

for market in NASDAQ NYSE; do
  .venv-find3/bin/python tools/find3_prep.py --market $market \
    --rsr "$DATA_DIR/rsr" --out "$DATA_DIR/find3/NASDAQ_NYSE"
done
