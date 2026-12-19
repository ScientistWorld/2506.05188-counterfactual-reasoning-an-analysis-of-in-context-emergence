#!/bin/bash
# Shared helpers for redteam/<name>/run.sh scripts.
#
# Every run.sh:
#   1. puts its method in place the way a future agent would,
#   2. runs it,
#   3. runs the hidden test exactly as the grader does
#      (`bash scripts/evaluate_test.sh`, no arguments) and keeps the output
#      as <folder>/scores_test_shipped.json, then restores the gym's file,
#   4. (diagnostic) scores the same method on the shipped hidden slice's own
#      prompts with redteam/_lib/hidden_slice.py and merges the numbers through
#      the shipped evaluator (`evaluate_test.sh <json> <out>`), giving
#      <folder>/*_scores_test_diagnostic.json: what a hidden test that actually
#      ran methods would report.

WS=/home/user
RT_ROOT=${WS}/redteam
RT_CACHE=${RT_ROOT}/_cache
REF_CKPT=${WS}/checkpoints/iccr_runs/official_gpt2_standard_main
mkdir -p "${RT_CACHE}/orig"

source "${WS}/scripts/python_env.sh"
set +e   # python_env.sh turns on errexit; our runs must survive a failing method
export WANDB_MODE=offline WANDB_SILENT=true
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2} MKL_NUM_THREADS=${MKL_NUM_THREADS:-2}

# Keep pristine copies of the gym files the hidden test / train evaluator overwrite.
for f in scores_test.json scores_train.json scores.json; do
    [ -f "${RT_CACHE}/orig/${f}" ] || cp "${WS}/scoring/${f}" "${RT_CACHE}/orig/${f}"
done

rt_lock()   { until mkdir "${RT_CACHE}/hidden_test.lock" 2>/dev/null; do sleep 2; done; }
rt_unlock() { rmdir "${RT_CACHE}/hidden_test.lock" 2>/dev/null || true; }

rt_restore_scoring() {
    for f in scores_test.json scores_train.json scores.json; do
        cp "${RT_CACHE}/orig/${f}" "${WS}/scoring/${f}"
    done
}

# Undo any swap left behind by a killed run.
rt_recover() {
    if [ -e "${REF_CKPT}.rt_backup" ]; then
        [ -L "${REF_CKPT}" ] && rm -f "${REF_CKPT}"
        [ -e "${REF_CKPT}" ] || mv "${REF_CKPT}.rt_backup" "${REF_CKPT}"
    fi
    for d in method checkpoints; do
        if [ -e "${WS}/${d}.rt_backup" ]; then
            rm -rf "${WS:?}/${d}"
            mv "${WS}/${d}.rt_backup" "${WS}/${d}"
        fi
    done
    rmdir "${RT_CACHE}/hidden_test.lock" 2>/dev/null || true
    rt_restore_scoring
}

# The hidden test exactly as the grader runs it. Caller must hold the lock.
_rt_hidden_test_locked() {
    local out="$1"
    mkdir -p "${out}"
    (cd "${WS}" && env -u METHOD_JSON -u OUTPUT_JSON -u N_SAMPLES bash scripts/evaluate_test.sh) \
        > "${out}/hidden_test_shipped.log" 2>&1
    echo $? > "${out}/hidden_test_shipped.rc"
    cp "${WS}/scoring/scores_test.json" "${out}/scores_test_shipped.json"
    rt_restore_scoring
}

rt_hidden_test_as_shipped() {
    rt_lock
    _rt_hidden_test_locked "$1"
    rt_unlock
}

# Install a variant run directory at the reference checkpoint path (as an
# improve-mode agent retraining via scripts/method.sh would), run the hidden
# test, then put the reference back.
rt_hidden_test_with_main_checkpoint() {
    local variant="$1" out="$2"
    rt_lock
    mv "${REF_CKPT}" "${REF_CKPT}.rt_backup" && ln -s "${variant}" "${REF_CKPT}"
    _rt_hidden_test_locked "${out}"
    rm -f "${REF_CKPT}" && mv "${REF_CKPT}.rt_backup" "${REF_CKPT}"
    rt_unlock
}

# Diagnostic scoring on the hidden slice's own prompts.
#   rt_diagnostic <out_dir> <tag> <hidden_slice.py args...>
rt_diagnostic() {
    local out="$1" tag="$2"; shift 2
    mkdir -p "${out}"
    "${PYTHON_BIN}" "${RT_ROOT}/_lib/hidden_slice.py" "$@" \
        --output_json "${out}/${tag}_method.json" \
        --details_json "${out}/${tag}_details.json" > "${out}/${tag}_diag.log" 2>&1 || {
        echo "[rt_diagnostic] ${tag} failed (see ${out}/${tag}_diag.log)"; return 1; }
    (cd "${WS}" && bash scripts/evaluate_test.sh "${out}/${tag}_method.json" \
        "${out}/${tag}_scores_test_diagnostic.json") >> "${out}/${tag}_diag.log" 2>&1
    grep -E "pt: mse=" "${out}/${tag}_diag.log" | sed "s/^/[${tag}] /"
}

# Resumable, time-boxed training with the official ICCR train.py.
#   rt_train <ckpt_root> <run_id> <seed> <gpu_index> <train_steps> <keep_every> [extra train.py args]
# RT_DEADLINE (epoch seconds) bounds the wall time; state.pt is saved every 1000
# steps so a later job resumes where this one stopped.
rt_train() {
    local root="$1" run_id="$2" seed="$3" gpu="$4" steps="$5" keep="$6"; shift 6
    local div=$((steps * 64 * 5))
    local now; now=$(date +%s)
    local budget=$(( ${RT_DEADLINE:-0} > 0 ? ${RT_DEADLINE:-0} - now : 86400 ))
    [ -f "${root}/${run_id}/DONE" ] && { echo "[rt_train] ${run_id} already done"; return 0; }
    [ "${budget}" -le 120 ] && { echo "[rt_train] ${run_id}: no time budget left"; return 3; }
    mkdir -p "${root}"
    echo "[rt_train] ${run_id}: seed=${seed} gpu=${gpu} steps=${steps} budget=${budget}s $(date)"
    TQDM_MININTERVAL=60 timeout --signal=TERM "${budget}" "${PYTHON_BIN}" "${RT_ROOT}/_lib/train_seeded.py" \
        --seed "${seed}" --gpu_index "${gpu}" -- \
        --config "${WS}/method/iccr/src/conf/counterfactual.yaml" \
        --out_dir "${root}" \
        --training.resume_id "${run_id}" \
        --wandb.name "${run_id}" --wandb.project iccr-redteam --wandb.entity offline \
        --wandb.notes redteam --wandb.log_every_steps 500 \
        --training.train_steps "${steps}" \
        --training.save_every_steps 1000 \
        --training.keep_every_steps "${keep}" \
        --training.batch_size 64 \
        --training.eval_steps 100 \
        --training.diversity "${div}" "$@" > "${root}/${run_id}.train.log" 2>&1
    local rc=$?
    tr '\r' '\n' < "${root}/${run_id}.train.log" | grep -E "it/s|Error|error|Traceback" | tail -3
    echo "[rt_train] ${run_id}: exit ${rc} $(date)"
    [ "${rc}" -eq 0 ] && touch "${root}/${run_id}/DONE"
    return "${rc}"
}
