#!/usr/bin/env bash
# Build the pinned Python 3.8 environment and check that it works.
#
#     ./setup.sh               creates .venv in this repo
#     VENV=/some/path ./setup.sh
#
# Needs git and uv (https://docs.astral.sh/uv/). Uses uv rather than conda because
# conda is not installed on the machine this was built on. The packages come from
# requirements.lock.txt either way. Downloading data is a separate step: see
# data_scripts/README.md.
set -euo pipefail

cd "$(dirname "$0")"
VENV="${VENV:-.venv}"

git submodule update --init third_party/alphagen
uv python install 3.8
uv venv --python 3.8 --seed --clear "$VENV"
VIRTUAL_ENV="$VENV" uv pip install -r requirements.lock.txt

PYTHONPATH=third_party/alphagen "$VENV/bin/python" -W ignore -c "
import qlib, torch, scripts.rl
print('qlib', qlib.__version__, '| torch', torch.__version__,
      '| mps', torch.backends.mps.is_available())"
"$VENV/bin/python" -m unittest discover -s tests 2>&1 | tail -1
echo "Environment ready: $VENV"
