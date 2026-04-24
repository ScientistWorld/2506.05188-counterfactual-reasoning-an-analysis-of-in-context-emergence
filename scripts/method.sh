#!/bin/bash
# Run the paper's released ICCR method on the core linear counterfactual task.
#
# Defaults are aligned with the paper's main GPT-2 regression experiment:
# decoder-only Transformer, 12 layers, 8 heads, width 256, trained for 50k
# steps on the additive linear counterfactual SCM.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

cd "${REPO_ROOT}"
source "${REPO_ROOT}/scripts/python_env.sh"

export PYTHONPATH="${REPO_ROOT}/method/vendor:${REPO_ROOT}/method/iccr/src:${REPO_ROOT}/method:${REPO_ROOT}:${PYTHONPATH:-}"
export WANDB_MODE="${WANDB_MODE:-offline}"
export WANDB_SILENT="${WANDB_SILENT:-true}"

CONFIG_PATH="${CONFIG_PATH:-${REPO_ROOT}/method/iccr/src/conf/counterfactual.yaml}"
RUN_ID="${RUN_ID:-official_gpt2_standard_main}"
RUN_ROOT="${RUN_ROOT:-${REPO_ROOT}/checkpoints/iccr_runs}"
RUN_DIR="${RUN_ROOT}/${RUN_ID}"
TRAIN_STEPS="${TRAIN_STEPS:-50000}"
SAVE_EVERY_STEPS="${SAVE_EVERY_STEPS:-1000}"
BATCH_SIZE="${BATCH_SIZE:-64}"
MODEL_N_DIMS="${MODEL_N_DIMS:-5}"
# The released dataset code requires large diversity values to equal
# train_steps * batch_size * n_dims. Keep the default dynamic so custom
# training horizons remain valid.
DIVERSITY="${DIVERSITY:-$((TRAIN_STEPS * BATCH_SIZE * MODEL_N_DIMS))}"
EVAL_STEPS="${EVAL_STEPS:-100}"
N_POINTS="${N_POINTS:-35}"
MODEL_NAME="${MODEL_NAME:-gpt2_standard}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-counterfactual_regression_main}"
DETAIL_JSON="${DETAIL_JSON:-${REPO_ROOT}/tmp/${RUN_ID}_details.json}"
TMP_JSON="${TMP_JSON:-${REPO_ROOT}/tmp/${RUN_ID}_scores.json}"

mkdir -p "${RUN_ROOT}" "${REPO_ROOT}/tmp"

echo "Running official ICCR method"
echo "  config_path: ${CONFIG_PATH}"
echo "  run_id: ${RUN_ID}"
echo "  run_dir: ${RUN_DIR}"
echo "  train_steps: ${TRAIN_STEPS}"
echo "  diversity: ${DIVERSITY}"
echo "  eval_steps: ${EVAL_STEPS}"

"${PYTHON_BIN}" "${REPO_ROOT}/method/launch_iccr.py" "${REPO_ROOT}/method/iccr/src/train.py" \
    --config "${CONFIG_PATH}" \
    --out_dir "${RUN_ROOT}" \
    --training.resume_id "${RUN_ID}" \
    --wandb.name "${RUN_ID}" \
    --wandb.project "iccr-reproduction" \
    --wandb.entity "offline" \
    --wandb.notes "Offline smoke run for the official ICCR implementation." \
    --wandb.log_every_steps 25 \
    --training.train_steps "${TRAIN_STEPS}" \
    --training.save_every_steps "${SAVE_EVERY_STEPS}" \
    --training.batch_size "${BATCH_SIZE}" \
    --training.eval_steps "${EVAL_STEPS}" \
    --training.diversity "${DIVERSITY}"

if [ ! -f "${RUN_DIR}/state.pt" ]; then
    echo "ERROR: official ICCR run did not produce ${RUN_DIR}/state.pt" >&2
    exit 1
fi

"${PYTHON_BIN}" "${REPO_ROOT}/method/launch_iccr.py" "${REPO_ROOT}/method/iccr_eval_official.py" \
    --run_dir "${RUN_DIR}" \
    --experiment "${EXPERIMENT_NAME}" \
    --model_name "${MODEL_NAME}" \
    --n_points "${N_POINTS}" \
    --eval_steps "${EVAL_STEPS}" \
    --batch_size "${BATCH_SIZE}" \
    --output_json "${TMP_JSON}" \
    --detail_json "${DETAIL_JSON}"

# Rebuild the baseline scaffold, then merge in the official-model result.
bash "${REPO_ROOT}/scripts/evaluate.sh" "${TMP_JSON}" "${REPO_ROOT}/scoring/scores.json"

echo "Official ICCR method complete."
