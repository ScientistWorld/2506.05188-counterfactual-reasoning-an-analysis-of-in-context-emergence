#!/bin/bash
# Run the paper's released ICCR method on the core linear counterfactual task.
#
# This entrypoint intentionally routes through the vendored upstream code under
# method/iccr/src rather than the local simplified scaffold.

set -euo pipefail

cd /home/user
source /home/user/scripts/python_env.sh

export PYTHONPATH="/home/user/method/iccr/src:/home/user:${PYTHONPATH:-}"
export WANDB_MODE="${WANDB_MODE:-offline}"
export WANDB_SILENT="${WANDB_SILENT:-true}"

RUN_ID="${RUN_ID:-official_one_head_smoke}"
RUN_ROOT="${RUN_ROOT:-/home/user/checkpoints/iccr_runs}"
RUN_DIR="${RUN_ROOT}/${RUN_ID}"
TRAIN_STEPS="${TRAIN_STEPS:-201}"
SAVE_EVERY_STEPS="${SAVE_EVERY_STEPS:-100}"
BATCH_SIZE="${BATCH_SIZE:-32}"
DIVERSITY="${DIVERSITY:-1000}"
EVAL_STEPS="${EVAL_STEPS:-20}"
N_POINTS="${N_POINTS:-35}"
MODEL_NAME="${MODEL_NAME:-full_8layer_1head}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-depth_comparison}"
DETAIL_JSON="${DETAIL_JSON:-/home/user/tmp/${RUN_ID}_details.json}"
TMP_JSON="${TMP_JSON:-/home/user/tmp/${RUN_ID}_scores.json}"

mkdir -p "${RUN_ROOT}" /home/user/tmp

echo "Running official ICCR method"
echo "  run_id: ${RUN_ID}"
echo "  run_dir: ${RUN_DIR}"
echo "  train_steps: ${TRAIN_STEPS}"
echo "  eval_steps: ${EVAL_STEPS}"

"${PYTHON_BIN}" /home/user/method/iccr/src/train.py \
    --config /home/user/method/iccr/src/conf/one_head.yaml \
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

"${PYTHON_BIN}" /home/user/method/iccr_eval_official.py \
    --run_dir "${RUN_DIR}" \
    --experiment "${EXPERIMENT_NAME}" \
    --model_name "${MODEL_NAME}" \
    --n_points "${N_POINTS}" \
    --eval_steps "${EVAL_STEPS}" \
    --batch_size "${BATCH_SIZE}" \
    --output_json "${TMP_JSON}" \
    --detail_json "${DETAIL_JSON}"

# Rebuild the baseline scaffold, then merge in the official-model result.
bash /home/user/scripts/evaluate.sh
bash /home/user/scripts/evaluate.sh "${TMP_JSON}" /home/user/scoring/scores.json

echo "Official ICCR method complete."
