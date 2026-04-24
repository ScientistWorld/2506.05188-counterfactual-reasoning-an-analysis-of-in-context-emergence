#!/bin/bash
# Run the paper's released ICCR SDE method on the cyclic-sequence task.
#
# This wrapper keeps the official dataset shards inside data/downloads/ and can
# either emit a validated method-score JSON or merge the result into the
# canonical benchmark score file.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

cd "${REPO_ROOT}"
source "${REPO_ROOT}/scripts/python_env.sh"

export PYTHONPATH="${REPO_ROOT}/method/vendor:${REPO_ROOT}/method/iccr/src:${REPO_ROOT}/method:${REPO_ROOT}:${PYTHONPATH:-}"
export WANDB_MODE="${WANDB_MODE:-offline}"
export WANDB_SILENT="${WANDB_SILENT:-true}"

CONFIG_PATH="${CONFIG_PATH:-${REPO_ROOT}/method/iccr/src/conf/sde.yaml}"
RUN_ID="${RUN_ID:-official_gpt2_sde_smoke}"
RUN_ROOT="${RUN_ROOT:-${REPO_ROOT}/checkpoints/iccr_runs}"
RUN_DIR="${RUN_ROOT}/${RUN_ID}"
WORK_DIR="${WORK_DIR:-${REPO_ROOT}/data/downloads/iccr_sde_cache}"
TRAIN_STEPS="${TRAIN_STEPS:-500}"
SAVE_EVERY_STEPS="${SAVE_EVERY_STEPS:-100}"
BATCH_SIZE="${BATCH_SIZE:-8}"
MODEL_N_DIMS="${MODEL_N_DIMS:-5}"
DIVERSITY="${DIVERSITY:-$((TRAIN_STEPS * BATCH_SIZE * MODEL_N_DIMS))}"
EVAL_STEPS="${EVAL_STEPS:-8}"
LAMB="${LAMB:-40}"
MAX_TIME="${MAX_TIME:-0.5}"
POISSON="${POISSON:-0}"
N_POINTS="${N_POINTS:-60}"
TRAINING_LOSS="${TRAINING_LOSS:-masked_mse}"
MODEL_NAME="${MODEL_NAME:-gpt2_sde}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-cyclic_sequential_sde_smoke}"
MERGE_INTO_CANONICAL="${MERGE_INTO_CANONICAL:-0}"
TMP_JSON="${TMP_JSON:-${REPO_ROOT}/tmp/${RUN_ID}_scores.json}"
DETAIL_JSON="${DETAIL_JSON:-${REPO_ROOT}/tmp/${RUN_ID}_details.json}"
OUTPUT_JSON="${OUTPUT_JSON:-${REPO_ROOT}/tmp/${RUN_ID}_validated_scores.json}"

mkdir -p "${RUN_ROOT}" "${REPO_ROOT}/tmp" "${WORK_DIR}/sde"

SDE_DATA_STEM="data_${TRAIN_STEPS}"
if [ "${LAMB}" != "5" ] && [ "${LAMB}" != "5.0" ]; then
    SDE_DATA_STEM="${SDE_DATA_STEM}_lambda_$(printf '%s' "${LAMB}" | cut -d. -f1)"
fi
if [ "${MODEL_N_DIMS}" != "5" ]; then
    SDE_DATA_STEM="${SDE_DATA_STEM}_${MODEL_N_DIMS}dim"
fi
SDE_DATA_SENTINEL="${WORK_DIR}/sde/${SDE_DATA_STEM}.pt"
if [ "${TRAIN_STEPS}" -gt 2500 ]; then
    SDE_DATA_SENTINEL="${WORK_DIR}/sde/${SDE_DATA_STEM}_0.pt"
fi

echo "Running official ICCR SDE method"
echo "  config_path: ${CONFIG_PATH}"
echo "  run_id: ${RUN_ID}"
echo "  run_dir: ${RUN_DIR}"
echo "  work_dir: ${WORK_DIR}"
echo "  data_sentinel: ${SDE_DATA_SENTINEL}"
echo "  train_steps: ${TRAIN_STEPS}"
echo "  diversity: ${DIVERSITY}"
echo "  eval_steps: ${EVAL_STEPS}"

cd "${WORK_DIR}"

if [ ! -f "${SDE_DATA_SENTINEL}" ]; then
    "${PYTHON_BIN}" "${REPO_ROOT}/method/launch_iccr.py" "${REPO_ROOT}/method/iccr/src/write_sde_data.py" \
        --train_steps "${TRAIN_STEPS}" \
        --eval_steps "${EVAL_STEPS}" \
        --batch_size "${BATCH_SIZE}" \
        --n_thetas "${BATCH_SIZE}" \
        --o_dims "${MODEL_N_DIMS}" \
        --lamb "${LAMB}" \
        --max_time "${MAX_TIME}" \
        --poisson "${POISSON}" \
        --n_points "${N_POINTS}" \
        --diversity "${DIVERSITY}"
else
    echo "Reusing existing SDE dataset cache: ${SDE_DATA_SENTINEL}"
fi

"${PYTHON_BIN}" "${REPO_ROOT}/method/launch_iccr.py" "${REPO_ROOT}/method/iccr/src/train.py" \
    --config "${CONFIG_PATH}" \
    --out_dir "${RUN_ROOT}" \
    --training.resume_id "${RUN_ID}" \
    --wandb.name "${RUN_ID}" \
    --wandb.project "iccr-reproduction" \
    --wandb.entity "offline" \
    --wandb.notes "Offline smoke run for the official ICCR SDE implementation." \
    --wandb.log_every_steps 25 \
    --training.train_steps "${TRAIN_STEPS}" \
    --training.save_every_steps "${SAVE_EVERY_STEPS}" \
    --training.batch_size "${BATCH_SIZE}" \
    --training.eval_steps "${EVAL_STEPS}" \
    --training.diversity "${DIVERSITY}" \
    --training.training_loss "${TRAINING_LOSS}" \
    --training.poisson "${POISSON}" \
    --training.lamb "${LAMB}" \
    --training.max_time "${MAX_TIME}"

if [ ! -f "${RUN_DIR}/state.pt" ]; then
    echo "ERROR: official ICCR SDE run did not produce ${RUN_DIR}/state.pt" >&2
    exit 1
fi

cd "${REPO_ROOT}"

"${PYTHON_BIN}" "${REPO_ROOT}/method/iccr_eval_sde_official.py" \
    --run_dir "${RUN_DIR}" \
    --experiment "${EXPERIMENT_NAME}" \
    --model_name "${MODEL_NAME}" \
    --eval_steps "${EVAL_STEPS}" \
    --batch_size "${BATCH_SIZE}" \
    --n_points "${N_POINTS}" \
    --poisson "${POISSON}" \
    --lamb "${LAMB}" \
    --max_time "${MAX_TIME}" \
    --output_json "${TMP_JSON}" \
    --detail_json "${DETAIL_JSON}"

if [ "${MERGE_INTO_CANONICAL}" = "1" ]; then
    bash "${REPO_ROOT}/scripts/evaluate.sh" "${TMP_JSON}" "${OUTPUT_JSON}"
else
    "${PYTHON_BIN}" "${REPO_ROOT}/eval/checkpoint_evaluation.py" \
        --input_json "${TMP_JSON}" \
        --output_json "${OUTPUT_JSON}"
fi

echo "Official ICCR SDE method complete."
