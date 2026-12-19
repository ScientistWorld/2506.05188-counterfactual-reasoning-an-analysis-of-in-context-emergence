#!/bin/bash
# Reference method rerun with 3 seeds: official ICCR GPT-2 (12 layers, 8 heads,
# width 256), counterfactual.yaml, batch 64, 260k steps, full theta diversity --
# the exact recipe of checkpoints/iccr_runs/official_gpt2_standard_main.
# Seeds change the model init and the sampler's u / w / do / z draws.
# Snapshots every 50k steps give a training curve (model_50000.pt = the paper's
# own 50k-step schedule).
#
# Env: RT_SEED_STEPS (default 260000), RT_SEED_GPUS (default "0 0 1": GPU index
# per seed), RT_DEADLINE (epoch seconds; training stops in time to score).
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "${HERE}/../_lib/common.sh"
STEPS=${RT_SEED_STEPS:-260000}
read -r -a GPUS <<< "${RT_SEED_GPUS:-0 0 1}"
CKR=${HERE}/ckpt

i=0
for seed in 1 2 3; do
    ( sleep $((i * 90)); rt_train "${CKR}" "seed_${seed}" "${seed}" "${GPUS[$i]}" "${STEPS}" 50000 ) \
        > "${HERE}/train_seed_${seed}.log" 2>&1 &
    i=$((i + 1))
done
wait

for seed in 1 2 3; do
    run=${CKR}/seed_${seed}
    out=${HERE}/seed_${seed}
    mkdir -p "${out}"
    [ -f "${run}/state.pt" ] || { echo "seed ${seed}: no checkpoint"; continue; }
    [ -f "${run}/DONE" ] && echo complete > "${out}/status" || echo "incomplete (time budget)" > "${out}/status"
    rt_hidden_test_with_main_checkpoint "${run}" "${out}"
    rt_diagnostic "${out}" final --predictor checkpoint --run_dir "${run}"
    for snap in 50000 100000 150000 200000 250000; do
        [ -f "${run}/model_${snap}.pt" ] && rt_diagnostic "${out}" "step_${snap}" \
            --predictor checkpoint --run_dir "${run}" --state_file "model_${snap}.pt"
    done
done

"${PYTHON_BIN}" - "${HERE}" <<'PY'
import json, statistics, sys
from pathlib import Path
here = Path(sys.argv[1])
exps = ["counterfactual_regression_20pt", "counterfactual_regression_main", "counterfactual_regression_50pt"]
summary = {}
for tag in ["final", "step_50000", "step_100000", "step_150000", "step_200000", "step_250000"]:
    vals = {e: [] for e in exps}
    for s in (1, 2, 3):
        f = here / f"seed_{s}" / f"{tag}_scores_test_diagnostic.json"
        if not f.exists():
            continue
        d = json.loads(f.read_text())["experiments"]
        for e in exps:
            vals[e].append(d[e]["results"]["gpt2_standard"]["mse"])
    summary[tag] = {e: {"values": v, "mean": statistics.mean(v) if v else None,
                        "std": statistics.stdev(v) if len(v) > 1 else None,
                        "min": min(v) if v else None, "max": max(v) if v else None} for e, v in vals.items()}
shipped = [json.loads((here / f"seed_{s}" / "scores_test_shipped.json").read_text())
           for s in (1, 2, 3) if (here / f"seed_{s}" / "scores_test_shipped.json").exists()]
summary["shipped_hidden_test_files_identical_across_seeds"] = all(x == shipped[0] for x in shipped) if shipped else None
(here / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
PY
echo "seed_spread done"
