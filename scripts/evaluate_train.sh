#!/bin/bash
# Visible train-slice evaluation (same measurement and interface as the hidden
# test, public prompts).
#
# Scores every submission slot under checkpoints/submission/<slot>/
# (config.json + model.pt) and writes scoring/scores_train.json plus
# scoring/scores_train_details.json. Extra arguments are passed through, e.g.
#   bash scripts/evaluate_train.sh --slots gpt2_standard
#   bash scripts/evaluate_train.sh --submission_root /path/to/other/submission
set -euo pipefail

WS="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${WS}"

PY=""
for candidate in /opt/conda/bin/python /usr/bin/python3 /usr/local/bin/python3; do
    if [ -x "${candidate}" ]; then PY="${candidate}"; break; fi
done
[ -n "${PY}" ] || PY="$(command -v python3)"

mkdir -p "${WS}/scoring"
env -u PYTHONPATH -u PYTHONSTARTUP -u PYTHONHOME "${PY}" -I "${WS}/eval/train/evaluate.py" \
    --submission_root "${WS}/checkpoints/submission" \
    --output_json "${WS}/scoring/scores_train.json" \
    --details_json "${WS}/scoring/scores_train_details.json" \
    "$@"
