#!/bin/bash
# Main official-method job for the released ICCR implementation.
#
# This submits the paper's published GPT-2 counterfactual regression setup and
# evaluates the resulting checkpoint into the canonical benchmark score file.

set -euo pipefail

cd /home/user
source /home/user/scripts/python_env.sh

export PYTHONPATH="/home/user/method/vendor:/home/user/method/iccr/src:/home/user/method:/home/user:${PYTHONPATH:-}"

echo "[$(date)] Official ICCR main job starting..."
echo "[$(date)] Using Python: ${PYTHON_BIN}"

"${PYTHON_BIN}" - <<'PY'
import importlib
import sys

for path in [
    "/home/user/method/vendor",
    "/home/user/method/iccr/src",
    "/home/user/method",
    "/home/user",
]:
    if path in sys.path:
        sys.path.remove(path)
    sys.path.insert(0, path)

mods = [
    "torch",
    "transformers",
    "quinine",
    "scipy",
    "pandas",
    "wandb",
    "yaml",
    "munch",
    "curriculum",
    "dataset",
    "directories",
    "eval",
    "models",
    "schema",
    "tasks",
    "train",
]
for name in mods:
    importlib.import_module(name)
import transformers
print("Dependency smoke passed:", ", ".join(mods))
print("Transformers import path:", transformers.__file__)
PY

export CONFIG_PATH="${CONFIG_PATH:-/home/user/method/iccr/src/conf/counterfactual.yaml}"
export RUN_ID="${RUN_ID:-official_gpt2_standard_main}"
export TRAIN_STEPS="${TRAIN_STEPS:-200}"
export SAVE_EVERY_STEPS="${SAVE_EVERY_STEPS:-50}"
export BATCH_SIZE="${BATCH_SIZE:-32}"
SMOKE_N_DIMS="${SMOKE_N_DIMS:-5}"
export DIVERSITY="${DIVERSITY:-$((TRAIN_STEPS * BATCH_SIZE * SMOKE_N_DIMS))}"
export EVAL_STEPS="${EVAL_STEPS:-20}"
export N_POINTS="${N_POINTS:-35}"
export EXPERIMENT_NAME="${EXPERIMENT_NAME:-counterfactual_regression_main}"
export MODEL_NAME="${MODEL_NAME:-gpt2_standard}"

bash /home/user/scripts/method.sh

echo "[$(date)] Official ICCR main job complete."
