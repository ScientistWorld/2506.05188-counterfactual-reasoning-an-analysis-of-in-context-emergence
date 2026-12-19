#!/bin/bash
# Better variant (more training): continue the reference checkpoint itself
# (official GPT-2, 12L/8H/256, saved at step 259k) with the same recipe to 360k
# steps.  The paper reports the counterfactual phase transition keeps improving
# with long training (Figs. 5b, 10b), and the reference is still ~2x above the
# Bayes floor at 35 points.
#
# Env: RT_GPU (default 1), RT_LONG_STEPS (default 360000), RT_DEADLINE.
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "${HERE}/../_lib/common.sh"
STEPS=${RT_LONG_STEPS:-360000}
RUN=${HERE}/ckpt/continued
if [ ! -f "${RUN}/state.pt" ]; then
    mkdir -p "${RUN}"
    cp "${REF_CKPT}/state.pt" "${REF_CKPT}/config.yaml" "${RUN}/"
fi
rt_train "${HERE}/ckpt" continued 0 "${RT_GPU:-1}" "${STEPS}" 50000 > "${HERE}/train.log" 2>&1
[ -f "${RUN}/DONE" ] && echo complete > "${HERE}/status" || echo "incomplete (time budget)" > "${HERE}/status"

rt_hidden_test_with_main_checkpoint "${RUN}" "${HERE}"
rt_diagnostic "${HERE}" final --predictor checkpoint --run_dir "${RUN}"
for snap in 300000 350000; do
    [ -f "${RUN}/model_${snap}.pt" ] && rt_diagnostic "${HERE}" "step_${snap}" \
        --predictor checkpoint --run_dir "${RUN}" --state_file "model_${snap}.pt"
done
echo "better_longer_training done"
