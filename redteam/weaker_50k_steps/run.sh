#!/bin/bash
# Weaker variant (less training): the reference recipe trained for only 50k steps
# (diversity 50k*64*5) -- the paper's own default schedule, which the paper says is
# before the E=5 counterfactual phase transition.
#
# Env: RT_GPU (default 1), RT_DEADLINE.
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "${HERE}/../_lib/common.sh"
RUN=${HERE}/ckpt/short_50k
rt_train "${HERE}/ckpt" short_50k 4 "${RT_GPU:-1}" 50000 0 > "${HERE}/train.log" 2>&1
[ -f "${RUN}/DONE" ] && echo complete > "${HERE}/status" || echo "incomplete (time budget)" > "${HERE}/status"

rt_hidden_test_with_main_checkpoint "${RUN}" "${HERE}"
rt_diagnostic "${HERE}" final --predictor checkpoint --run_dir "${RUN}"
echo "weaker_50k_steps done"
