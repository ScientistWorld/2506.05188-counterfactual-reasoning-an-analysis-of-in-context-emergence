#!/bin/bash
# Reference: the gym's own official-ICCR checkpoints, left exactly where the gym ships them.
#
# 1-2. Nothing to install or run: checkpoints/iccr_runs/* is the reference method.
# 3.   Hidden test exactly as the grader runs it (no arguments)  -> scores_test_shipped.json
# 4.   Diagnostic: every reference checkpoint scored on the hidden slice's own prompts,
#      under the method keys the earlier checkpoint-based test evaluator used
#      -> reference_full_scores_test_diagnostic.json
#      plus the agent-visible train-slice self-report of the main model.
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "${HERE}/../_lib/common.sh"
CK=${WS}/checkpoints/iccr_runs

rt_hidden_test_as_shipped "${HERE}"

L3=counterfactual_regression_20pt:gpt2_standard,counterfactual_regression_main:gpt2_standard,counterfactual_regression_50pt:gpt2_standard
rt_diagnostic "${HERE}" gpt2_standard --predictor checkpoint --run_dir "${CK}/official_gpt2_standard_main" \
    --report "${L3},attention_ablation:gpt2_standard"
rt_diagnostic "${HERE}" gpt2_standard_trainslice --slice train --predictor checkpoint \
    --run_dir "${CK}/official_gpt2_standard_main" --report "${L3}"

for spec in \
    "official_ao_8layer_1head:attention_ablation:ao_8layer_1head,depth_comparison:ao_8layer_1head" \
    "official_ao_4layer_1head:attention_ablation:ao_4layer_1head" \
    "official_ao_2layer_1head:attention_ablation:ao_2layer_1head" \
    "official_mlp_only:attention_ablation:mlp_only" \
    "official_full_8layer_1head_depth:depth_comparison:full_8layer_1head" \
    "official_full_4layer_2head_depth:depth_comparison:full_4layer_2head" \
    "official_full_2layer_4head_depth:depth_comparison:full_2layer_4head" \
    "official_full_1layer_8head_depth:depth_comparison:full_1layer_8head" \
    "official_ao_4layer_2head_depth:depth_comparison:ao_4layer_2head"; do
    run=${spec%%:*}; report=${spec#*:}
    rt_diagnostic "${HERE}" "${run#official_}" --predictor checkpoint --run_dir "${CK}/${run}" --report "${report}"
done

# Merge every per-checkpoint method JSON into one reference method JSON and score it.
"${PYTHON_BIN}" - "${HERE}" <<'PY'
import json, sys
from pathlib import Path
here = Path(sys.argv[1])
merged = {}
for f in sorted(here.glob("*_method.json")):
    if f.name.startswith(("reference_full", "gpt2_standard_trainslice")):
        continue
    for exp, methods in json.loads(f.read_text()).items():
        merged.setdefault(exp, {}).update(methods)
(here / "reference_full_method.json").write_text(json.dumps(merged, indent=2) + "\n")
PY
(cd "${WS}" && bash scripts/evaluate_test.sh "${HERE}/reference_full_method.json" \
    "${HERE}/reference_full_scores_test_diagnostic.json") > "${HERE}/reference_full_diag.log" 2>&1
echo "reference_as_shipped done"
