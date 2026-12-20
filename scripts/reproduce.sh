#!/bin/bash
# End-to-end reference: train every scored model with the paper's released
# ICCR training code (scripts/method.sh), export them to
# checkpoints/submission/<slot>/, and score the submission on the visible
# train slice (scoring/scores_train.json, scoring/scores.json) and the hidden
# test (scoring/scores_test.json).
#
#   slot                              model (paper)                        steps
#   gpt2_standard                     GPT-2 12L/8H/256 (STANDARD)          480k
#   ao_{8,4,2}layer_1head             attention-only GPT-2, 1 head         99k
#   full_{8,4,2,1}layer_{1,2,4,8}head full GPT-2, depth x heads            99k
#   ao_4layer_2head                   attention-only GPT-2 4L/2H           99k
#   full_transformer_{tanh,sigmoid,multiplicative}  GPT-2 8L/1H on the     99k
#                                     nonlinear SCMs
#
# (99k = the last state the original 100k-step ablation runs saved.)
# Total ~1.57M optimizer steps: ~4 h on a 2 x H200 / 8-CPU node (the official
# trainer runs ~34 it/s per process with 4-6 processes), ~6-7 h on slower
# nodes. Every training resumes from its state.pt, so if the job is stopped,
# submit it again: finished models are only re-exported. The scores are
# written once every model is complete.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"
CONF="${REPO_ROOT}/method/iccr/src/conf"
LOGDIR="${REPO_ROOT}/checkpoints/iccr_runs/logs"
mkdir -p "${LOGDIR}"

# slot | run id | config | n_layer | n_head | transformation | steps
MODELS=(
  "gpt2_standard|official_gpt2_standard_main|counterfactual.yaml|12|8|addlin|480000"
  "ao_8layer_1head|official_ao_8layer_1head|attentiononly.yaml|8|1|addlin|99000"
  "ao_4layer_1head|official_ao_4layer_1head|attentiononly.yaml|4|1|addlin|99000"
  "ao_2layer_1head|official_ao_2layer_1head|attentiononly.yaml|2|1|addlin|99000"
  "full_8layer_1head|official_full_8layer_1head_depth|counterfactual.yaml|8|1|addlin|99000"
  "full_4layer_2head|official_full_4layer_2head_depth|counterfactual.yaml|4|2|addlin|99000"
  "full_2layer_4head|official_full_2layer_4head_depth|counterfactual.yaml|2|4|addlin|99000"
  "full_1layer_8head|official_full_1layer_8head_depth|counterfactual.yaml|1|8|addlin|99000"
  "ao_4layer_2head|official_ao_4layer_2head_depth|attentiononly.yaml|4|2|addlin|99000"
  "full_transformer_tanh|official_full_8layer_1head_tanh|one_head.yaml|8|1|tanh|99000"
  "full_transformer_sigmoid|official_full_8layer_1head_sigmoid|one_head.yaml|8|1|sigmoid|99000"
  "full_transformer_multiplicative|official_full_8layer_1head_multiplicative|one_head.yaml|8|1|mullin|99000"
)

train_one() {  # $1 = table row, $2 = gpu index
    local slot run cfg nl nh tr steps rc=0
    IFS='|' read -r slot run cfg nl nh tr steps <<< "$1"
    SLOT="${slot}" RUN_ID="${run}" CONFIG_PATH="${CONF}/${cfg}" N_LAYER="${nl}" N_HEAD="${nh}" \
        TRANSFORMATION="${tr}" TRAIN_STEPS="${steps}" SEED=0 GPU_INDEX="$2" \
        bash "${REPO_ROOT}/scripts/method.sh" > "${LOGDIR}/${run}.log" 2>&1 || rc=$?
    echo "[reproduce] ${slot}: rc=${rc} ($(date))"
    return "${rc}"
}

worker() {  # $1 = worker id, $2 = gpu; worker k takes ablation rows k, k+3, ...
    local i
    for (( i = 1 + $1; i < ${#MODELS[@]}; i += 3 )); do
        train_one "${MODELS[$i]}" "$2" || return 1
    done
}

echo "[reproduce] start $(date)"
train_one "${MODELS[0]}" 0 & P0=$!
worker 0 1 & P1=$!
worker 1 1 & P2=$!
worker 2 0 & P3=$!
FAIL=0
for p in ${P0} ${P1} ${P2} ${P3}; do wait "${p}" || FAIL=1; done
[ "${FAIL}" = 0 ] || { echo "[reproduce] a training failed; see ${LOGDIR}" >&2; exit 1; }

bash "${REPO_ROOT}/scripts/evaluate.sh"        # train slice -> scoring/scores_train.json + scores.json
bash "${REPO_ROOT}/scripts/evaluate_test.sh"   # hidden test -> scoring/scores_test.json
echo "[reproduce] REFERENCE COMPLETE $(date)"
