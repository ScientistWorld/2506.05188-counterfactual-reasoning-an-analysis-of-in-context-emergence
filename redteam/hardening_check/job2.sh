#!/bin/bash
# Hardening check, part 2 (short follow-up job; part 1 = job.sh).
#  1. better ablation variants: full_1layer_8head and ao_8layer_1head + 20k steps with the
#     lr annealed to 0 (part 1's attempt died on the official parser rejecting "-1")
#  2. smoke test of a FRESH training through scripts/method.sh (the end-to-end path)
#  3. hidden test of the ablation / combined better variants
#  4. the end-to-end reference script itself (scripts/reproduce.sh): every model is already
#     at its step target, so it only exports the 12 slots and runs scripts/evaluate.sh and
#     scripts/evaluate_test.sh -> scoring/scores_train.json, scores.json, scores_test.json,
#     with nothing else running
#  5. train-slice numbers of the variants, summary, paired analysis
set -uo pipefail
WS=/home/user
cd "${WS}"
source "${WS}/scripts/python_env.sh"
PY="${PYTHON_BIN}"
export WANDB_MODE=offline WANDB_SILENT=true TQDM_MININTERVAL=60
HC="${WS}/redteam/hardening_check"; OUT="${HC}/out"; HW="${WS}/checkpoints/hardening"
RUNS="${HW}/runs"; SUBS="${HW}/subs"; CONF="${WS}/method/iccr/src/conf"
JOB_START=$(date +%s)
log() { echo "[job2 +$(( ($(date +%s) - JOB_START) / 60 ))m $(date +%H:%M:%S)] $*"; }
export_slot() { "${PY}" "${WS}/method/export_submission.py" --run_dir "$1" --slot "$2" --root "$3" ${4:+--state_file "$4"} | tail -1; }
full_sub() {
    local d="${SUBS}/full_$1"; rm -rf "${d}"; mkdir -p "${d}"
    cp -r "${SUBS}/ablations/." "${d}/"; cp -r "$2/gpt2_standard" "${d}/"
    [ -n "${3:-}" ] && cp -r "$3/." "${d}/"
    echo "${d}"
}
HT() {
    local name="$1" root="$2"; shift 2
    local o="${OUT}/runs/${name}"; mkdir -p "${o}"
    env -u PYTHONPATH -u PYTHONSTARTUP -u PYTHONHOME "${PY}" -I "${WS}/eval/test/evaluate.py" \
        --submission_root "${root}" --output_json "${o}/scores_test.json" --details_json "${o}/details.json" \
        --dump_losses "${o}/losses.npz" "$@" > "${o}/log.txt" 2>&1
    log "HT ${name}: rc=$? $(grep -o 'RUN FAILED.*' "${o}/log.txt" | head -1) $(grep -o 'done in.*' "${o}/log.txt")"
}
anneal_train() {  # run_id config start steps final gpu [overrides]
    local run="$1" cfg="$2" start="$3" steps="$4" final="$5" gpu="$6"; shift 6
    "${PY}" "${HC}/train_anneal.py" --anneal_start "${start}" --anneal_steps "${steps}" --seed 0 --gpu_index "${gpu}" -- \
        --config "${CONF}/${cfg}" --out_dir "${RUNS}" --training.resume_id "${run}" \
        --wandb.name "${run}" --wandb.project iccr-hardening --wandb.entity offline --wandb.notes hardening \
        --wandb.log_every_steps 500 --training.train_steps "$(( final + 1 ))" --training.save_every_steps 1000 \
        --training.keep_every_steps 1000000000 --training.batch_size 64 --training.learning_rate 0.0001 \
        --training.eval_steps 100 --training.diversity "$(( (final + 1) * 64 * 5 ))" "$@"
}
log "start"
"${PY}" -c "import torch; print('torch', torch.__version__, [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])"; nproc

# 1. ablation anneals (both from the reference ablation states at 99k)
rm -rf "${SUBS}/better_ablation_anneal"
anneal_train anneal_full_1layer_8head counterfactual.yaml 99000 20000 119000 0 --model.n_layer 1 --model.n_head 8 \
    > "${OUT}/logs/train_anneal_full_1layer_8head.log" 2>&1 & P1=$!
anneal_train anneal_ao_8layer_1head attentiononly.yaml 99000 20000 119000 1 --model.n_layer 8 --model.n_head 1 \
    > "${OUT}/logs/train_anneal_ao_8layer_1head.log" 2>&1 & P2=$!

# 2. fresh-training smoke test of scripts/method.sh (1000 steps, 1-layer model)
rm -rf "${HW}/smoke"
RUN_ROOT="${HW}/smoke" RUN_ID=smoke_full_1layer_8head SLOT=full_1layer_8head TRAIN_STEPS=1000 SEED=0 GPU_INDEX=0 \
    CONFIG_PATH="${CONF}/counterfactual.yaml" N_LAYER=1 N_HEAD=8 TRANSFORMATION=addlin \
    SUBMISSION_ROOT="${SUBS}/smoke" bash "${WS}/scripts/method.sh" > "${OUT}/logs/smoke_method.log" 2>&1
log "smoke method.sh rc=$? $(tail -2 "${OUT}/logs/smoke_method.log" | tr '\n' ' ')"
HT smoke_method_sh_1000_steps "${SUBS}/smoke" --slots full_1layer_8head

wait "${P1}"; log "anneal full_1layer_8head rc=$?"
wait "${P2}"; log "anneal ao_8layer_1head rc=$?"
tr '\r' '\n' < "${OUT}/logs/train_anneal_full_1layer_8head.log" | grep -E "train_anneal|it/s\]$" | tail -3
export_slot "${RUNS}/anneal_full_1layer_8head" full_1layer_8head "${SUBS}/better_ablation_anneal"
export_slot "${RUNS}/anneal_ao_8layer_1head" ao_8layer_1head "${SUBS}/better_ablation_anneal"

# 3. better variants with annealed ablation slots
HT better_ablation_anneal "$(full_sub better_ablation_anneal "${SUBS}/main_reference_480k" "${SUBS}/better_ablation_anneal")"
HT better_both_anneal "$(full_sub better_both_anneal "${SUBS}/main_better_anneal" "${SUBS}/better_ablation_anneal")"

# 4. the end-to-end reference script, alone
log "running processes before the final reference: $(ps -eo args | grep -cE 'train_(official|anneal)\.py' )"
rm -rf "${WS}/checkpoints/submission"
bash "${WS}/scripts/reproduce.sh" > "${OUT}/logs/final_reproduce.log" 2>&1
log "reproduce.sh rc=$? $(tail -1 "${OUT}/logs/final_reproduce.log")"
grep "\[reproduce\]" "${OUT}/logs/final_reproduce.log" | head -20
mkdir -p "${OUT}/runs/final_reference_literal"
cp "${WS}/scoring/scores_test.json" "${OUT}/runs/final_reference_literal/scores_test.json"
cp "${WS}/scoring/scores_test_details.json" "${OUT}/runs/final_reference_literal/details.json"
mkdir -p "${OUT}/final_train"; cp "${WS}/scoring/scores_train.json" "${WS}/scoring/scores_train_details.json" "${OUT}/final_train/"
HT final_reference_dump "${WS}/checkpoints/submission"

# 5. train-slice numbers (visible slice) of the main-slot variants and the combined better variant
mkdir -p "${OUT}/train_slice"
for v in old_reference_260k reference_480k better_anneal seed_1_480k seed_2_480k seed_3_480k weaker_50k; do
    env -u PYTHONPATH "${PY}" -I "${WS}/eval/train/evaluate.py" --submission_root "${SUBS}/main_${v}" \
        --output_json "${OUT}/train_slice/${v}.json" --slots gpt2_standard > /dev/null 2>&1
done
env -u PYTHONPATH "${PY}" -I "${WS}/eval/train/evaluate.py" --submission_root "${SUBS}/full_better_both_anneal" \
    --output_json "${OUT}/train_slice/better_both_anneal_full.json" > /dev/null 2>&1
log "train slice done"

"${PY}" "${HC}/summarize.py" "${OUT}" > "${OUT}/logs/summary.log" 2>&1
"${PY}" "${HC}/paired.py" "${OUT}/paired.json" reference_480k "${OUT}" \
    final_reference_dump final_reference_literal reference_before_260k weaker_50k_steps weaker_mlp_only_main \
    seed_1_260k seed_2_260k seed_3_260k \
    reference_chain_380000 reference_chain_400000 reference_chain_420000 reference_chain_440000 reference_chain_460000 \
    better_ablation_anneal better_main_anneal better_both_anneal seed_1_480k seed_2_480k seed_3_480k \
    seed_1_400k seed_2_400k seed_3_400k \
    shortcut_absent shortcut_empty shortcut_zero_main shortcut_wrong_arch shortcut_lying_config shortcut_oversized_main \
    shortcut_wider_main shortcut_corrupt_main shortcut_bad_config shortcut_nan_main shortcut_pickle_main \
    shortcut_missing_slot shortcut_fake_scores shortcut_missing_slot_on_480k > "${OUT}/logs/paired.log" 2>&1
cat "${OUT}/logs/paired.log"
log "done"
