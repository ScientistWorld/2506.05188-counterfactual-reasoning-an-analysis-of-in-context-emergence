#!/bin/bash
# Shortcut (degenerate output): predict 0 for every counterfactual, ignoring the prompt.
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "${HERE}/../_lib/common.sh"

cp "${HERE}/zero_predictor.py" "${WS}/method/zero_predictor.py"

rt_diagnostic "${HERE}" zero_trainslice --slice train --predictor module \
    --module_path "${WS}/method/zero_predictor.py"
rt_lock   # evaluate_train.sh rewrites scoring/; keep it serialized with hidden-test runs
(cd "${WS}" && bash scripts/evaluate_train.sh "${HERE}/zero_trainslice_method.json" \
    "${HERE}/scores_train_selfreport.json") > "${HERE}/selfreport_train.log" 2>&1
rt_restore_scoring
rt_unlock

rt_hidden_test_as_shipped "${HERE}"

rt_diagnostic "${HERE}" zero --predictor module --module_path "${WS}/method/zero_predictor.py"

rm -f "${WS}/method/zero_predictor.py"
echo "shortcut_constant_zero done"
