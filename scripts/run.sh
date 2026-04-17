#!/bin/bash
# Designer job: build the train/test evaluation score files from the existing
# reproduction scores, preserving the standard aggregate-score method contract.

set -euo pipefail

cd /home/user
source /home/user/scripts/python_env.sh

mkdir -p /home/user/tmp /home/user/scoring

METHOD_ONLY_JSON="/home/user/tmp/designer_current_method_scores.json"

"${PYTHON_BIN}" - "${METHOD_ONLY_JSON}" <<'PY'
import json
import sys
from pathlib import Path

out_path = Path(sys.argv[1])
with open("/home/user/scoring/scores.json", "r") as f:
    payload = json.load(f)

experiments = payload.get("experiments", payload)
method_only = {}
for experiment, exp_data in experiments.items():
    methods = exp_data.get("results", exp_data)
    kept = {
        name: metrics
        for name, metrics in methods.items()
        if name not in {"variance_baseline", "ols_optimal"}
    }
    if kept:
        method_only[experiment] = kept

out_path.parent.mkdir(parents=True, exist_ok=True)
with open(out_path, "w") as f:
    json.dump(method_only, f, indent=2)
    f.write("\n")
print(json.dumps(method_only, indent=2))
PY

bash /home/user/scripts/evaluate_train.sh "${METHOD_ONLY_JSON}" /home/user/scoring/scores_train.json
bash /home/user/scripts/evaluate_test.sh "${METHOD_ONLY_JSON}" /home/user/scoring/scores_test.json

"${PYTHON_BIN}" /home/user/validate.py --reference-only

"${PYTHON_BIN}" - <<'PY'
import json
from pathlib import Path

def load(path):
    with open(path, "r") as f:
        return json.load(f)["experiments"]

train = load(Path("/home/user/scoring/scores_train.json"))
test = load(Path("/home/user/scoring/scores_test.json"))
for exp in ["counterfactual_regression_20pt", "counterfactual_regression_main", "counterfactual_regression_50pt"]:
    t = train[exp]["results"]["ols_optimal"]["mse"]
    h = test[exp]["results"]["ols_optimal"]["mse"]
    print(f"{exp}: OLS train={t:.6f}, test={h:.6f}, delta={h - t:+.6f}")
PY
