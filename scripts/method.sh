#!/bin/bash
# Train ONE model with the paper's released ICCR training code
# (method/iccr/src/train.py, unmodified; launched through
# method/train_official.py for seeding and container workarounds) and export it
# to a submission slot under checkpoints/submission/<SLOT>/.
#
# Environment (defaults = the reference main model, paper STANDARD GPT-2):
#   SLOT            submission slot to write                 (gpt2_standard)
#   RUN_ID          run directory under checkpoints/iccr_runs (official_gpt2_standard_main)
#   CONFIG_PATH     official config                          (method/iccr/src/conf/counterfactual.yaml)
#   TRAIN_STEPS     last optimizer step, saved as state.pt    (480000; multiple of 1000)
#   SEED            run seed (model init + data sampler)     (0)
#   GPU_INDEX       visible GPU to pin the process to        (0)
#   FAMILY N_LAYER N_HEAD N_EMBD   optional architecture overrides
#   TRANSFORMATION  addlin | tanh | sigmoid | mullin         (config default: addlin)
#   KEEP_EVERY      also keep model_<step>.pt every K steps  (0 = off)
#
# Fixed step target, no wall-clock limit. Resumable: an existing state.pt in
# the run directory is continued; a finished run is only re-exported.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"
source "${REPO_ROOT}/scripts/python_env.sh"

export WANDB_MODE="${WANDB_MODE:-offline}"
export WANDB_SILENT="${WANDB_SILENT:-true}"
export TQDM_MININTERVAL="${TQDM_MININTERVAL:-60}"

SLOT="${SLOT:-gpt2_standard}"
RUN_ID="${RUN_ID:-official_gpt2_standard_main}"
RUN_ROOT="${RUN_ROOT:-${REPO_ROOT}/checkpoints/iccr_runs}"
CONFIG_PATH="${CONFIG_PATH:-${REPO_ROOT}/method/iccr/src/conf/counterfactual.yaml}"
TRAIN_STEPS="${TRAIN_STEPS:-480000}"
SEED="${SEED:-0}"
GPU_INDEX="${GPU_INDEX:-0}"
KEEP_EVERY="${KEEP_EVERY:-0}"
SUBMISSION_ROOT="${SUBMISSION_ROOT:-${REPO_ROOT}/checkpoints/submission}"
RUN_DIR="${RUN_ROOT}/${RUN_ID}"

if (( TRAIN_STEPS % 1000 != 0 )); then
    echo "TRAIN_STEPS must be a multiple of 1000 (state.pt is written every 1000 steps)" >&2
    exit 2
fi
# The official trainer runs steps [start, train_steps) and saves at multiples
# of 1000, so train_steps = TRAIN_STEPS + 1 makes step TRAIN_STEPS the saved
# state. Full data diversity (one fresh latent per sequence and dimension) must
# equal train_steps * batch_size * n_dims in the released dataset code.
STEPS_ARG=$((TRAIN_STEPS + 1))
DIVERSITY=$((STEPS_ARG * 64 * 5))

saved_step() {
    [ -f "${RUN_DIR}/state.pt" ] || { echo -1; return; }
    "${PYTHON_BIN}" -c "import torch,sys; print(int(torch.load(sys.argv[1], map_location='cpu', weights_only=False)['train_step']))" "${RUN_DIR}/state.pt"
}

EXTRA=()
[ -n "${FAMILY:-}" ] && EXTRA+=(--model.family "${FAMILY}")
[ -n "${N_LAYER:-}" ] && EXTRA+=(--model.n_layer "${N_LAYER}")
[ -n "${N_HEAD:-}" ] && EXTRA+=(--model.n_head "${N_HEAD}")
[ -n "${N_EMBD:-}" ] && EXTRA+=(--model.n_embd "${N_EMBD}")
[ -n "${TRANSFORMATION:-}" ] && EXTRA+=(--training.transformation "${TRANSFORMATION}")
# (the official argument parser rejects negative values on the command line, so
#  "no snapshots" is the config default -1 and the flag is only passed when K > 0)
(( KEEP_EVERY > 0 )) && EXTRA+=(--training.keep_every_steps "${KEEP_EVERY}")

DONE_STEP="$(saved_step)"
echo "[method] ${RUN_ID} -> slot ${SLOT}: target step ${TRAIN_STEPS}, saved step ${DONE_STEP}, seed ${SEED}, gpu ${GPU_INDEX} ($(date))"
if (( DONE_STEP < TRAIN_STEPS )); then
    mkdir -p "${RUN_ROOT}"
    "${PYTHON_BIN}" "${REPO_ROOT}/method/train_official.py" --seed "${SEED}" --gpu_index "${GPU_INDEX}" -- \
        --config "${CONFIG_PATH}" \
        --out_dir "${RUN_ROOT}" \
        --training.resume_id "${RUN_ID}" \
        --wandb.name "${RUN_ID}" --wandb.project iccr-reproduction --wandb.entity offline \
        --wandb.notes "ICCR reproduction" --wandb.log_every_steps 500 \
        --training.train_steps "${STEPS_ARG}" \
        --training.save_every_steps 1000 \
        --training.batch_size 64 \
        --training.learning_rate 0.0001 \
        --training.eval_steps 100 \
        --training.diversity "${DIVERSITY}" \
        ${EXTRA[@]+"${EXTRA[@]}"}
    DONE_STEP="$(saved_step)"
fi
if (( DONE_STEP != TRAIN_STEPS )); then
    echo "[method] ${RUN_ID}: state.pt is at step ${DONE_STEP}, expected ${TRAIN_STEPS}" >&2
    exit 1
fi
"${PYTHON_BIN}" "${REPO_ROOT}/method/export_submission.py" --run_dir "${RUN_DIR}" --slot "${SLOT}" --root "${SUBMISSION_ROOT}"
echo "[method] ${RUN_ID} done ($(date))"
