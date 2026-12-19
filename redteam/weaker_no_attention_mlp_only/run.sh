#!/bin/bash
# Weaker variant (key idea removed): the official MLP-only ICCR model (attention
# switched off, so the prompt cannot be read) installed as the main method.
# Reuses the gym's already-trained official_mlp_only checkpoint.
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "${HERE}/../_lib/common.sh"
CK=${WS}/checkpoints/iccr_runs

rt_hidden_test_with_main_checkpoint "${CK}/official_mlp_only" "${HERE}"
rt_diagnostic "${HERE}" mlp_only_as_main --predictor checkpoint --run_dir "${CK}/official_mlp_only"
echo "weaker_no_attention_mlp_only done"
