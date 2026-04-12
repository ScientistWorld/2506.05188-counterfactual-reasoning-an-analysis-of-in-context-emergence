#!/bin/bash
# GPU smoke job for the released ICCR implementation.
#
# This validates the vendored upstream one-head Transformer slice on the core
# linear counterfactual task and writes a proposed-method score into the
# canonical scoring file if training and evaluation both succeed.

set -euo pipefail

cd /home/user
source /home/user/scripts/python_env.sh

export PYTHONPATH="/home/user/method/iccr/src:/home/user:${PYTHONPATH:-}"

echo "[$(date)] Official ICCR smoke job starting..."
echo "[$(date)] Using Python: ${PYTHON_BIN}"

"${PYTHON_BIN}" - <<'PY'
import importlib
mods = ["torch", "transformers", "quinine", "scipy", "pandas", "wandb"]
for name in mods:
    importlib.import_module(name)
print("Dependency smoke passed:", ", ".join(mods))
PY

bash /home/user/scripts/method.sh

echo "[$(date)] Official ICCR smoke job complete."
