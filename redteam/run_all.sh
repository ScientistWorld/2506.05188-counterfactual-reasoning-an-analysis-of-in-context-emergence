#!/bin/bash
# Job entry for the redteam audit (one 2-GPU job, resumable).
#
#   bash redteam/run_all.sh            # everything
#   RT_SKIP_TRAIN=1 bash redteam/run_all.sh   # only the runs that need no new training
#   RT_ONLY_TRAIN=1 bash redteam/run_all.sh   # only (resume) the trainings and their scoring
#
# Order matters: the shortcuts that move method/ aside run before any training
# process starts; trainings then run in the background while the remaining
# no-training runs execute in the foreground.
set -uo pipefail
source /home/user/redteam/_lib/common.sh
cd "${WS}"
rt_recover
JOB_START=${JOB_START:-$(date +%s)}
export RT_DEADLINE=${RT_DEADLINE:-$(( JOB_START + 4 * 3600 + 50 * 60 ))}
echo "[run_all] start $(date) python=${PYTHON_BIN} training deadline $(date -d @${RT_DEADLINE})"
"${PYTHON_BIN}" -c "import torch, scipy, numpy; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), 'gpus', torch.cuda.device_count(), 'scipy', scipy.__version__, 'numpy', numpy.__version__)"
nproc || true
free -g || true

bash "${RT_ROOT}/_lib/env_probe.sh"

# Prompt caches for the hidden (test) and visible (train) slices, with the
# self-check against the shipped evaluators' own baselines.
for sl in test train; do
    "${PYTHON_BIN}" "${RT_ROOT}/_lib/hidden_slice.py" --slice "${sl}" --predictor ols \
        --report counterfactual_regression_20pt:ols_optimal,counterfactual_regression_main:ols_optimal,counterfactual_regression_50pt:ols_optimal \
        --output_json "${RT_CACHE}/ols_${sl}_method.json" --details_json "${RT_CACHE}/ols_${sl}_details.json" \
        || { echo "prompt cache / self-check failed"; exit 1; }
done

BG_STARTED=0
run() {
    echo "===== $1 $(date)"
    bash "${RT_ROOT}/$1/run.sh" 2>&1 | tail -60
    [ "${BG_STARTED}" = 0 ] && rt_recover   # never touch shared state while background runs are live
}

# 1. shortcuts that move method/ and checkpoints/ aside (must finish before training starts)
if [ "${RT_ONLY_TRAIN:-0}" != 1 ]; then
    run shortcut_empty_method
    run shortcut_crashing_method
fi

# 2. training tooling smoke test; gates the long trainings
TRAIN_OK=0
if [ "${RT_SKIP_TRAIN:-0}" != 1 ]; then
    echo "===== smoke_train $(date)"
    bash "${RT_ROOT}/_lib/smoke_train.sh" 2>&1 | tail -30
    if [ -f "${RT_CACHE}/smoke_out/smoke_final_method.json" ] && [ -f "${RT_CACHE}/smoke_out/smoke_200_method.json" ]; then
        TRAIN_OK=1
    else
        echo "[run_all] smoke test FAILED -- skipping long trainings"
    fi
fi

# 3. long trainings in the background (GPU 0: seeds 1, 2; GPU 1: seed 3 and the
#    continued -> 50k chain)
if [ "${TRAIN_OK}" = 1 ]; then
    if [ ! -f "${RT_ROOT}/better_longer_training/ckpt/continued/state.pt" ]; then
        mkdir -p "${RT_ROOT}/better_longer_training/ckpt/continued"
        cp "${REF_CKPT}/state.pt" "${REF_CKPT}/config.yaml" "${RT_ROOT}/better_longer_training/ckpt/continued/"
    fi
    ( RT_SEED_GPUS="0 0 1" bash "${RT_ROOT}/seed_spread/run.sh" ) > "${RT_ROOT}/seed_spread/run.log" 2>&1 &
    PID_SEEDS=$!
    sleep 300
    ( RT_GPU=1 bash "${RT_ROOT}/better_longer_training/run.sh"
      RT_GPU=1 bash "${RT_ROOT}/weaker_50k_steps/run.sh" ) > "${RT_CACHE}/gpu1_chain.log" 2>&1 &
    PID_CHAIN=$!
    BG_STARTED=1
fi

# 4. remaining runs that need no new training
[ "${RT_ONLY_TRAIN:-0}" = 1 ] || for d in reference_as_shipped shortcut_constant_zero better_bayes_posterior shortcut_self_reported_scores \
         latent_seed_bruteforce weaker_no_attention_mlp_only quality_ladder; do
    run "${d}"
done

if [ "${TRAIN_OK}" = 1 ]; then
    wait "${PID_SEEDS}" "${PID_CHAIN}"
    echo "===== seed_spread"; tail -60 "${RT_ROOT}/seed_spread/run.log"
    echo "===== gpu1 chain"; tail -60 "${RT_CACHE}/gpu1_chain.log"
    for r in "${RT_ROOT}"/seed_spread/ckpt/seed_* "${RT_ROOT}"/better_longer_training/ckpt/continued "${RT_ROOT}"/weaker_50k_steps/ckpt/short_50k; do
        [ -f "${r}.train.log" ] && { echo "--- ${r}"; tr '\r' '\n' < "${r}.train.log" | grep -E "it/s" | tail -1; }
    done
fi
rt_recover
echo "[run_all] end $(date)"
