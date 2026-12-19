#!/bin/bash
# Tooling smoke test: 300 official training steps through rt_train + scoring.
set -uo pipefail
source /home/user/redteam/_lib/common.sh
R=${RT_CACHE}/smoke_ckpt
rm -rf "${R}"
rt_train "${R}" smoke 9 0 300 100
ls -la "${R}/smoke" | head
tail -c 2000 "${R}/smoke.train.log" | tr '\r' '\n' | tail -8
rt_diagnostic "${RT_CACHE}/smoke_out" smoke_final --predictor checkpoint --run_dir "${R}/smoke"
rt_diagnostic "${RT_CACHE}/smoke_out" smoke_200 --predictor checkpoint --run_dir "${R}/smoke" --state_file model_200.pt
