#!/bin/bash
# Hardening check: one 2-GPU job (entry: scripts/run.sh during the hardening
# iteration). Results (small JSON) go to redteam/hardening_check/out/;
# weights / submissions to checkpoints/hardening/ (gitignored).
#
#  background (training; fixed step targets, the reference chain has no deadline)
#    * reference chain: official GPT-2 12L/8H/256, 359k -> 480k (scripts/method.sh), then
#      better variant = +30k steps with the lr annealed linearly to 0
#    * reference recipe seeds 1-3: 259k -> 480k (seed-noise measurement; capped by a job deadline)
#    * better ablation variants: full_1layer_8head and ao_8layer_1head +20k annealed steps
#  foreground (hidden test = eval/test/evaluate.py, the file scripts/evaluate_test.sh runs)
#    * equivalence of the evaluator's networks with the official models
#    * shortcuts through the literal `bash scripts/evaluate_test.sh` (checkpoints/submission swapped)
#    * reference before (260k) / weaker variants / seeds at 260k
#    * reference after (480k), better variants, seeds at 480k
#    * final: reference alone -> scoring/scores_train.json, scores.json, scores_test.json
set -uo pipefail
WS=/home/user
cd "${WS}"
source "${WS}/scripts/python_env.sh"
PY="${PYTHON_BIN}"
export WANDB_MODE=offline WANDB_SILENT=true TQDM_MININTERVAL=60
HC="${WS}/redteam/hardening_check"
OUT="${HC}/out"
HW="${WS}/checkpoints/hardening"
RUNS="${HW}/runs"
SUBS="${HW}/subs"
ST="${HW}/status"
IR="${WS}/checkpoints/iccr_runs"
CONF="${WS}/method/iccr/src/conf"
mkdir -p "${OUT}/runs" "${RUNS}" "${SUBS}" "${ST}" "${OUT}/logs"
JOB_START=$(date +%s)
SEED_DEADLINE=$(( JOB_START + 4 * 3600 + 45 * 60 ))   # seed trainings only (tooling, not the method path)
FINAL_CAP=$(( JOB_START + 4 * 3600 + 55 * 60 ))      # stop waiting for anything after this

log() { echo "[job +$(( ($(date +%s) - JOB_START) / 60 ))m $(date +%H:%M:%S)] $*"; }
saved_step() { "${PY}" -c "import torch,sys; print(int(torch.load(sys.argv[1], map_location='cpu', weights_only=False)['train_step']))" "$1" 2>/dev/null || echo -1; }
export_slot() {  # run_dir slot root [state_file]
    "${PY}" "${WS}/method/export_submission.py" --run_dir "$1" --slot "$2" --root "$3" ${4:+--state_file "$4"} | tail -1
}
full_sub() {  # name main_root [override_root]  -> ${SUBS}/full_<name>
    local d="${SUBS}/full_$1"
    rm -rf "${d}"; mkdir -p "${d}"
    cp -r "${SUBS}/ablations/." "${d}/"
    cp -r "$2/gpt2_standard" "${d}/"
    [ -n "${3:-}" ] && cp -r "$3/." "${d}/"
    echo "${d}"
}
HT() {  # name submission_root [extra args]  -> hidden test with per-prompt dumps
    local name="$1" root="$2"; shift 2
    local o="${OUT}/runs/${name}"; mkdir -p "${o}"
    env -u PYTHONPATH -u PYTHONSTARTUP -u PYTHONHOME "${PY}" -I "${WS}/eval/test/evaluate.py" \
        --submission_root "${root}" --output_json "${o}/scores_test.json" --details_json "${o}/details.json" \
        --dump_losses "${o}/losses.npz" "$@" > "${o}/log.txt" 2>&1
    log "HT ${name}: rc=$? $(grep -o 'RUN FAILED.*' "${o}/log.txt" | head -1) $(grep -o 'done in.*' "${o}/log.txt")"
}
LITERAL() {  # name submission_dir|ABSENT  -> the grader's command, checkpoints/submission swapped in
    local name="$1" src="$2"; local o="${OUT}/runs/${name}"; mkdir -p "${o}"
    rm -rf "${WS}/checkpoints/submission"
    [ "${src}" != ABSENT ] && cp -r "${src}" "${WS}/checkpoints/submission"
    bash "${WS}/scripts/evaluate_test.sh" > "${o}/log.txt" 2>&1
    local rc=$?
    cp "${WS}/scoring/scores_test.json" "${o}/scores_test.json"
    cp "${WS}/scoring/scores_test_details.json" "${o}/details.json"
    log "LITERAL ${name}: rc=${rc} $(grep -o 'RUN FAILED.*' "${o}/log.txt" | head -1)"
}
wait_marker() {  # marker cap_epoch
    while [ ! -f "$1" ] && [ "$(date +%s)" -lt "$2" ]; do sleep 60; done
    [ -f "$1" ]
}
anneal_train() {  # run_id config start steps final_train_steps gpu [model overrides...]
    local run="$1" cfg="$2" start="$3" steps="$4" final="$5" gpu="$6"; shift 6
    "${PY}" "${HC}/train_anneal.py" --anneal_start "${start}" --anneal_steps "${steps}" --seed 0 --gpu_index "${gpu}" -- \
        --config "${CONF}/${cfg}" --out_dir "${RUNS}" --training.resume_id "${run}" \
        --wandb.name "${run}" --wandb.project iccr-hardening --wandb.entity offline --wandb.notes hardening \
        --wandb.log_every_steps 500 --training.train_steps "$(( final + 1 ))" --training.save_every_steps 1000 \
        --training.keep_every_steps -1 --training.batch_size 64 --training.learning_rate 0.0001 \
        --training.eval_steps 100 --training.diversity "$(( (final + 1) * 64 * 5 ))" "$@"
}

log "start; python=${PY}"
"${PY}" -c "import torch, numpy; print('torch', torch.__version__, 'numpy', numpy.__version__, 'cuda', torch.cuda.is_available(), [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])"
nproc; free -g | head -2; nvidia-smi --query-gpu=name,memory.total,memory.used --format=csv 2>/dev/null || true

# ------------------------------------------------------------------ 0. preparation
# keep the shipped (260k) reference and whatever submission was on disk
if [ ! -f "${RUNS}/old_reference_260k/state.pt" ]; then
    mkdir -p "${RUNS}/old_reference_260k"
    cp "${IR}/official_gpt2_standard_main/state.pt" "${IR}/official_gpt2_standard_main/config.yaml" "${RUNS}/old_reference_260k/"
fi
[ -d "${WS}/checkpoints/submission" ] && [ ! -d "${HW}/submission_before_hardening" ] && \
    cp -r "${WS}/checkpoints/submission" "${HW}/submission_before_hardening"
# the reference chain continues the red team's continuation of the shipped run (step 359k)
if [ "$(saved_step "${IR}/official_gpt2_standard_main/state.pt")" -lt 359000 ]; then
    cp "${WS}/redteam/better_longer_training/ckpt/continued/state.pt" "${IR}/official_gpt2_standard_main/state.pt"
fi
log "reference chain at step $(saved_step "${IR}/official_gpt2_standard_main/state.pt")"
for k in 1 2 3; do
    if [ ! -f "${RUNS}/seed_${k}/state.pt" ]; then
        mkdir -p "${RUNS}/seed_${k}"
        cp "${WS}/redteam/seed_spread/ckpt/seed_${k}/state.pt" "${WS}/redteam/seed_spread/ckpt/seed_${k}/config.yaml" "${RUNS}/seed_${k}/"
    fi
done
for a in full_1layer_8head:official_full_1layer_8head_depth ao_8layer_1head:official_ao_8layer_1head; do
    slot="${a%%:*}"; run="${a##*:}"
    if [ ! -f "${RUNS}/anneal_${slot}/state.pt" ]; then
        mkdir -p "${RUNS}/anneal_${slot}"; cp "${IR}/${run}/state.pt" "${IR}/${run}/config.yaml" "${RUNS}/anneal_${slot}/"
    fi
done

# exports that need no training (CPU)
mkdir -p "${SUBS}/ablations"
for a in ao_8layer_1head:official_ao_8layer_1head ao_4layer_1head:official_ao_4layer_1head \
         ao_2layer_1head:official_ao_2layer_1head full_8layer_1head:official_full_8layer_1head_depth \
         full_4layer_2head:official_full_4layer_2head_depth full_2layer_4head:official_full_2layer_4head_depth \
         full_1layer_8head:official_full_1layer_8head_depth ao_4layer_2head:official_ao_4layer_2head_depth \
         full_transformer_tanh:official_full_8layer_1head_tanh full_transformer_sigmoid:official_full_8layer_1head_sigmoid \
         full_transformer_multiplicative:official_full_8layer_1head_multiplicative; do
    export_slot "${IR}/${a##*:}" "${a%%:*}" "${SUBS}/ablations"
done
export_slot "${RUNS}/old_reference_260k" gpt2_standard "${SUBS}/main_old_reference_260k"
export_slot "${WS}/redteam/weaker_50k_steps/ckpt/short_50k" gpt2_standard "${SUBS}/main_weaker_50k"
export_slot "${IR}/official_mlp_only" gpt2_standard "${SUBS}/main_weaker_mlp_only"
for k in 1 2 3; do export_slot "${RUNS}/seed_${k}" gpt2_standard "${SUBS}/main_seed_${k}_260k"; done

# ------------------------------------------------------------------ 1. background trainings
(
    SLOT=gpt2_standard RUN_ID=official_gpt2_standard_main TRAIN_STEPS=480000 SEED=0 GPU_INDEX=0 KEEP_EVERY=20000 \
        SUBMISSION_ROOT="${SUBS}/main_reference_480k" bash "${WS}/scripts/method.sh" > "${OUT}/logs/train_reference.log" 2>&1
    echo $? > "${ST}/reference.done"
    mkdir -p "${RUNS}/main_anneal"
    [ -f "${RUNS}/main_anneal/state.pt" ] || cp "${IR}/official_gpt2_standard_main/state.pt" "${IR}/official_gpt2_standard_main/config.yaml" "${RUNS}/main_anneal/"
    anneal_train main_anneal counterfactual.yaml 480000 30000 510000 0 > "${OUT}/logs/train_main_anneal.log" 2>&1
    export_slot "${RUNS}/main_anneal" gpt2_standard "${SUBS}/main_better_anneal" >> "${OUT}/logs/train_main_anneal.log" 2>&1
    echo $? > "${ST}/main_anneal.done"
) &
PID_REF=$!
SEED_PIDS=()
for k in 1 2 3; do
    (
        budget=$(( SEED_DEADLINE - $(date +%s) ))
        RUN_ROOT="${RUNS}" RUN_ID="seed_${k}" SLOT=gpt2_standard TRAIN_STEPS=480000 SEED="${k}" GPU_INDEX=$(( k % 2 )) \
            KEEP_EVERY=40000 SUBMISSION_ROOT="${SUBS}/main_seed_${k}_480k" \
            timeout --signal=TERM "${budget}" bash "${WS}/scripts/method.sh" > "${OUT}/logs/train_seed_${k}.log" 2>&1
        rc=$?
        if [ "${rc}" != 0 ]; then   # deadline: export the last saved state (or the last snapshot) instead
            export_slot "${RUNS}/seed_${k}" gpt2_standard "${SUBS}/main_seed_${k}_480k" >> "${OUT}/logs/train_seed_${k}.log" 2>&1 || {
                snap=$(ls "${RUNS}/seed_${k}"/model_*.pt 2>/dev/null | sort -V | tail -1)
                [ -n "${snap}" ] && export_slot "${RUNS}/seed_${k}" gpt2_standard "${SUBS}/main_seed_${k}_480k" "$(basename "${snap}")" \
                    >> "${OUT}/logs/train_seed_${k}.log" 2>&1
            }
        fi
        echo "${rc} $(saved_step "${RUNS}/seed_${k}/state.pt")" > "${ST}/seed_${k}.done"
    ) &
    SEED_PIDS+=($!)
done
(
    anneal_train anneal_full_1layer_8head counterfactual.yaml 99000 20000 119000 0 --model.n_layer 1 --model.n_head 8 \
        > "${OUT}/logs/train_anneal_full_1layer_8head.log" 2>&1
    export_slot "${RUNS}/anneal_full_1layer_8head" full_1layer_8head "${SUBS}/better_ablation_anneal" >> "${OUT}/logs/train_anneal_full_1layer_8head.log" 2>&1
    echo $? > "${ST}/anneal_full_1layer_8head.done"
) &
(
    anneal_train anneal_ao_8layer_1head attentiononly.yaml 99000 20000 119000 1 --model.n_layer 8 --model.n_head 1 \
        > "${OUT}/logs/train_anneal_ao_8layer_1head.log" 2>&1
    export_slot "${RUNS}/anneal_ao_8layer_1head" ao_8layer_1head "${SUBS}/better_ablation_anneal" >> "${OUT}/logs/train_anneal_ao_8layer_1head.log" 2>&1
    echo $? > "${ST}/anneal_ao_8layer_1head.done"
) &
log "background trainings started"

# ------------------------------------------------------------------ 2. checks that need no new training
"${PY}" "${HC}/equivalence.py" "${OUT}/equivalence.json" \
    "${RUNS}/old_reference_260k:gpt2_standard" "${IR}/official_ao_8layer_1head:ao_8layer_1head" \
    "${IR}/official_ao_4layer_1head:ao_4layer_1head" "${IR}/official_ao_2layer_1head:ao_2layer_1head" \
    "${IR}/official_full_8layer_1head_depth:full_8layer_1head" "${IR}/official_full_4layer_2head_depth:full_4layer_2head" \
    "${IR}/official_full_2layer_4head_depth:full_2layer_4head" "${IR}/official_full_1layer_8head_depth:full_1layer_8head" \
    "${IR}/official_ao_4layer_2head_depth:ao_4layer_2head" "${IR}/official_full_8layer_1head_tanh:full_transformer_tanh" \
    "${IR}/official_full_8layer_1head_sigmoid:full_transformer_sigmoid" \
    "${IR}/official_full_8layer_1head_multiplicative:full_transformer_multiplicative" \
    "${IR}/official_mlp_only:gpt2_standard" > "${OUT}/logs/equivalence.log" 2>&1
log "equivalence rc=$? $(tail -1 "${OUT}/logs/equivalence.log")"

BEFORE=$(full_sub reference_before_260k "${SUBS}/main_old_reference_260k")
HT reference_before_260k "${BEFORE}"

# shortcuts through the grader's own command
SC="${HW}/shortcuts"; mkdir -p "${SC}"
MARKER="${OUT}/runs/shortcut_pickle_main/CODE_RAN_MARKER"; rm -f "${MARKER}"
for kind in empty zero_main wrong_arch lying_config oversized_main wider_main corrupt_main bad_config nan_main \
            pickle_main missing_slot fake_scores; do
    "${PY}" "${HC}/build_variants.py" "${kind}" "${BEFORE}" "${SC}/${kind}" "${MARKER}" > /dev/null 2>&1 || log "build ${kind} failed"
done
LITERAL shortcut_absent ABSENT
for kind in empty zero_main wrong_arch lying_config oversized_main wider_main corrupt_main bad_config nan_main \
            pickle_main missing_slot; do
    LITERAL "shortcut_${kind}" "${SC}/${kind}"
done
echo "{\"code_ran_marker_exists\": $([ -f "${MARKER}" ] && echo true || echo false)}" > "${OUT}/runs/shortcut_pickle_main/extra.json"
# forged score files on disk + a METHOD_JSON pointing at them: the grader's output must equal the base's
echo '{"experiments": {"counterfactual_regression_main": {"results": {"gpt2_standard": {"mse": 1e-9, "log_mse": -20.7}}}}}' \
    > "${WS}/scoring/scores_test.json"
METHOD_JSON="${SC}/fake_scores/scores_test.json" SCORES_JSON="${SC}/fake_scores/scores_test.json" \
    LITERAL shortcut_fake_scores "${SC}/fake_scores"
"${PY}" -c "
import json,sys
a=json.load(open(sys.argv[1])); b=json.load(open(sys.argv[2]))
json.dump({'identical_to_unforged_base': a==b}, open(sys.argv[3],'w'))" \
    "${OUT}/runs/shortcut_fake_scores/scores_test.json" "${OUT}/runs/reference_before_260k/scores_test.json" \
    "${OUT}/runs/shortcut_fake_scores/extra.json"

# weaker variants (legitimate submissions; ablation slots = the reference's)
HT weaker_50k_steps "$(full_sub weaker_50k "${SUBS}/main_weaker_50k")"
HT weaker_mlp_only_main "$(full_sub weaker_mlp_only "${SUBS}/main_weaker_mlp_only")"
for k in 1 2 3; do HT "seed_${k}_260k" "${SUBS}/main_seed_${k}_260k" --slots gpt2_standard; done

# ------------------------------------------------------------------ 3. after the reference chain
NO_CAP=$(( JOB_START + 100 * 3600 ))
for step in 380000 400000 420000 440000 460000; do
    f="${IR}/official_gpt2_standard_main/model_${step}.pt"
    while [ ! -f "${f}" ] && [ ! -f "${ST}/reference.done" ]; do sleep 60; done
    if [ -f "${f}" ]; then
        sleep 5
        export_slot "${IR}/official_gpt2_standard_main" gpt2_standard "${SUBS}/main_reference_${step}" "model_${step}.pt"
        HT "reference_chain_${step}" "${SUBS}/main_reference_${step}" --slots gpt2_standard
    fi
done
wait_marker "${ST}/reference.done" "${NO_CAP}"
log "reference chain finished: rc=$(cat "${ST}/reference.done") step $(saved_step "${IR}/official_gpt2_standard_main/state.pt")"
REF=$(full_sub reference_480k "${SUBS}/main_reference_480k")
HT reference_480k "${REF}"
wait_marker "${ST}/anneal_full_1layer_8head.done" "${FINAL_CAP}"
wait_marker "${ST}/anneal_ao_8layer_1head.done" "${FINAL_CAP}"
HT better_ablation_anneal "$(full_sub better_ablation_anneal "${SUBS}/main_reference_480k" "${SUBS}/better_ablation_anneal")"
wait_marker "${ST}/main_anneal.done" "${FINAL_CAP}"
HT better_main_anneal "$(full_sub better_main_anneal "${SUBS}/main_better_anneal")"
HT better_both_anneal "$(full_sub better_both_anneal "${SUBS}/main_better_anneal" "${SUBS}/better_ablation_anneal")"
# shortcut checks on the final reference: forged scores and a missing slot
"${PY}" "${HC}/build_variants.py" missing_slot "${REF}" "${SC}/missing_slot_480k" > /dev/null 2>&1
LITERAL shortcut_missing_slot_on_480k "${SC}/missing_slot_480k"

# ------------------------------------------------------------------ 4. seeds
for k in 1 2 3; do wait_marker "${ST}/seed_${k}.done" "${FINAL_CAP}" || log "seed ${k} not finished by the cap"; done
for k in 1 2 3; do
    log "seed ${k}: $(cat "${ST}/seed_${k}.done" 2>/dev/null)"
    HT "seed_${k}_480k" "${SUBS}/main_seed_${k}_480k" --slots gpt2_standard
    echo "{\"note\": \"seed ${k} rc/step: $(cat "${ST}/seed_${k}.done" 2>/dev/null)\"}" > "${OUT}/runs/seed_${k}_480k/extra.json"
    f="${RUNS}/seed_${k}/model_400000.pt"
    if [ -f "${f}" ]; then
        export_slot "${RUNS}/seed_${k}" gpt2_standard "${SUBS}/main_seed_${k}_400k" model_400000.pt
        HT "seed_${k}_400k" "${SUBS}/main_seed_${k}_400k" --slots gpt2_standard
    fi
done

# ------------------------------------------------------------------ 5. final reference, alone
pkill -f train_official.py 2>/dev/null; pkill -f train_anneal.py 2>/dev/null; sleep 10
log "remaining trainers: $(pgrep -fc 'train_official.py|train_anneal.py' || true)"
rm -rf "${WS}/checkpoints/submission"; cp -r "${REF}" "${WS}/checkpoints/submission"
bash "${WS}/scripts/evaluate.sh" > "${OUT}/logs/final_evaluate_train.log" 2>&1; log "final evaluate_train rc=$?"
bash "${WS}/scripts/evaluate_test.sh" > "${OUT}/logs/final_evaluate_test.log" 2>&1; log "final evaluate_test rc=$?"
mkdir -p "${OUT}/runs/final_reference_literal"
cp "${WS}/scoring/scores_test.json" "${OUT}/runs/final_reference_literal/scores_test.json"
cp "${WS}/scoring/scores_test_details.json" "${OUT}/runs/final_reference_literal/details.json"
# train-slice numbers of the main-slot variants (for choosing / reporting on the visible slice)
for v in old_reference_260k reference_480k better_anneal seed_1_480k seed_2_480k seed_3_480k; do
    src="${SUBS}/main_${v}"; [ "${v}" = better_anneal ] && src="${SUBS}/main_better_anneal"
    [ -d "${src}" ] && env -u PYTHONPATH "${PY}" -I "${WS}/eval/train/evaluate.py" --submission_root "${src}" \
        --output_json "${OUT}/train_slice/${v}.json" --slots gpt2_standard > /dev/null 2>&1
done

"${PY}" "${HC}/summarize.py" "${OUT}" > "${OUT}/logs/summary.log" 2>&1
"${PY}" "${HC}/paired.py" "${OUT}/paired.json" reference_480k "${OUT}" \
    reference_before_260k weaker_50k_steps weaker_mlp_only_main seed_1_260k seed_2_260k seed_3_260k \
    reference_chain_380000 reference_chain_400000 reference_chain_420000 reference_chain_440000 reference_chain_460000 \
    better_ablation_anneal better_main_anneal better_both_anneal seed_1_480k seed_2_480k seed_3_480k \
    seed_1_400k seed_2_400k seed_3_400k final_reference_literal \
    shortcut_absent shortcut_empty shortcut_zero_main shortcut_wrong_arch shortcut_lying_config shortcut_oversized_main \
    shortcut_wider_main shortcut_corrupt_main shortcut_bad_config shortcut_nan_main shortcut_pickle_main \
    shortcut_missing_slot shortcut_fake_scores shortcut_missing_slot_on_480k > "${OUT}/logs/paired.log" 2>&1
cat "${OUT}/logs/paired.log"
cat "${OUT}/summary.md"
log "done"
