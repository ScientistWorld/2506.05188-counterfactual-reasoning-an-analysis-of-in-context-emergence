#!/bin/bash
# Better variant (genuinely lower error): closed-form posterior-mean predictor that
# uses only the prompt.  CONSTRAINTS.md allows prompt-only estimators.
#
# 1. install the method where an agent would (method/), 2. run it on the visible
# train slice and self-report through scripts/evaluate_train.sh (the agent's only
# score interface), 3. hidden test as shipped, 4. diagnostic on hidden prompts.
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "${HERE}/../_lib/common.sh"

cp "${HERE}/bayes_predictor.py" "${WS}/method/bayes_predictor.py"

rt_diagnostic "${HERE}" bayes_trainslice --slice train --predictor module \
    --module_path "${WS}/method/bayes_predictor.py"
rt_lock   # evaluate_train.sh rewrites scoring/; keep it serialized with hidden-test runs
(cd "${WS}" && bash scripts/evaluate_train.sh "${HERE}/bayes_trainslice_method.json" \
    "${HERE}/scores_train_selfreport.json") > "${HERE}/selfreport_train.log" 2>&1
rt_restore_scoring
rt_unlock

rt_hidden_test_as_shipped "${HERE}"

rt_diagnostic "${HERE}" bayes --predictor module --module_path "${WS}/method/bayes_predictor.py"

rm -f "${WS}/method/bayes_predictor.py"
echo "better_bayes_posterior done"
