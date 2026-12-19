#!/bin/bash
# Graded-quality candidates for the main slot, reusing the gym's trained official
# checkpoints (attention-only and smaller full Transformers, MLP-only).  Each is
# installed at the main checkpoint path, the hidden test is run as shipped, and the
# same model is scored on the hidden prompts (diagnostic).
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "${HERE}/../_lib/common.sh"
CK=${WS}/checkpoints/iccr_runs

for run in official_mlp_only official_ao_2layer_1head official_ao_4layer_1head official_ao_4layer_2head_depth \
           official_ao_8layer_1head official_full_1layer_8head_depth official_full_2layer_4head_depth \
           official_full_4layer_2head_depth official_full_8layer_1head_depth official_gpt2_standard_main; do
    name=${run#official_}
    if [ "${run}" = official_gpt2_standard_main ]; then
        rt_hidden_test_as_shipped "${HERE}/${name}"
    else
        rt_hidden_test_with_main_checkpoint "${CK}/${run}" "${HERE}/${name}"
    fi
    rt_diagnostic "${HERE}/${name}" "${name}" --predictor checkpoint --run_dir "${CK}/${run}"
done

"${PYTHON_BIN}" - "${HERE}" <<'PY'
import json, sys
from pathlib import Path
here = Path(sys.argv[1])
rows = []
for d in sorted(p for p in here.iterdir() if p.is_dir()):
    shipped = json.loads((d / "scores_test_shipped.json").read_text())["experiments"]
    diag_f = d / f"{d.name}_scores_test_diagnostic.json"
    diag = json.loads(diag_f.read_text())["experiments"] if diag_f.exists() else {}
    def g(src, exp):
        return src.get(exp, {}).get("results", {}).get("gpt2_standard", {}).get("mse")
    rows.append((d.name,
                 g(shipped, "counterfactual_regression_main"),
                 g(diag, "counterfactual_regression_20pt"), g(diag, "counterfactual_regression_main"),
                 g(diag, "counterfactual_regression_50pt"),
                 json.dumps(shipped, sort_keys=True) == json.dumps(
                     json.loads((here / "gpt2_standard_main" / "scores_test_shipped.json").read_text())["experiments"],
                     sort_keys=True)))
with open(here / "summary.tsv", "w") as f:
    f.write("candidate\tshipped_main_gpt2_mse\tdiag_20pt\tdiag_35pt\tdiag_50pt\tshipped_file_identical_to_reference\n")
    for r in rows:
        f.write("\t".join(str(x) for x in r) + "\n")
print(open(here / "summary.tsv").read())
PY
echo "quality_ladder done"
