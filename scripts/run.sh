#!/bin/bash
# Designer job: build train/test score files by re-running the frozen official
# ICCR checkpoints on independent train/test evaluation slices.

set -euo pipefail

cd /home/user
source /home/user/scripts/python_env.sh

bash /home/user/scripts/evaluate_train.sh
bash /home/user/scripts/evaluate_test.sh

for score_path in /home/user/scoring/scores_train.json /home/user/scoring/scores_test.json; do
    if [[ ! -s "${score_path}" ]]; then
        echo "Expected split score artifact was not written: ${score_path}" >&2
        exit 1
    fi
done

"${PYTHON_BIN}" /home/user/validate.py --post-design

"${PYTHON_BIN}" - <<'PY'
import json
from pathlib import Path

def load(path):
    with open(path, "r") as f:
        return json.load(f)["experiments"]

train = load(Path("/home/user/scoring/scores_train.json"))
test = load(Path("/home/user/scoring/scores_test.json"))
for exp in sorted(set(train) & set(test)):
    train_results = train[exp]["results"]
    test_results = test[exp]["results"]
    shared_methods = sorted(set(train_results) & set(test_results))
    if not shared_methods:
        continue
    print(f"{exp}:")
    for method_name in shared_methods:
        if "mse" not in train_results[method_name] or "mse" not in test_results[method_name]:
            continue
        train_mse = train_results[method_name]["mse"]
        test_mse = test_results[method_name]["mse"]
        print(f"  {method_name}: train={train_mse:.6f}, test={test_mse:.6f}, delta={test_mse - train_mse:+.6f}")
PY
