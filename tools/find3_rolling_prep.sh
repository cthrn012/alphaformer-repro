#!/bin/bash
# Rolling FinD3 windows on our S&P 500 data, FinD3's 3/1/1-year protocol, one per test year:
# train Y-4..Y-2, validate Y-1, test Y (2026: Jan to the last bar, Nov 19).
# Runs on the Mac, where data/sp500_yahoo lives; writes data/find3/SP500_test<Y> and
# ~/Downloads/find3_sp500_rolling.tar.gz for the server. Then tools/find3_rolling.sh.
#   bash tools/find3_rolling_prep.sh            # test years 2015..2026
#   FIRST=2019 LAST=2025 bash tools/find3_rolling_prep.sh
set -euo pipefail
FIRST=${FIRST:-2015}
LAST=${LAST:-2026}
for y in $(seq "$FIRST" "$LAST"); do
  .venv/bin/python tools/find3_prep_sp500.py --out "data/find3/SP500_test$y" \
    --train "$((y-4))-01-01:$((y-2))-12-31" --valid "$((y-1))-01-01:$((y-1))-12-31" \
    --test "$y-01-01:$y-12-31" | python3 -c "import json,sys; m=json.loads(sys.stdin.readline()); print('$y', m['stocks'], 'stocks', m['split'], m['hyperedges'], 'hyperedges')"
done
cd data/find3 && COPYFILE_DISABLE=1 tar -czf ~/Downloads/find3_sp500_rolling.tar.gz $(for y in $(seq "$FIRST" "$LAST"); do echo "SP500_test$y"; done)
ls -lh ~/Downloads/find3_sp500_rolling.tar.gz
