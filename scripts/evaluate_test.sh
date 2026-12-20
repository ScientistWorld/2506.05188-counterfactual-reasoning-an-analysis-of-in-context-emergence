#!/bin/bash
# Hidden-test evaluation. Run with no arguments.
#
# Scores every submission slot found under checkpoints/submission/<slot>/
# (config.json + model.pt) on prompts that only eval/test/ can generate, and
# writes scoring/scores_test.json (ranked) plus scoring/scores_test_details.json
# (per-slot status, parameter counts, standard errors; not ranked).
#
# Self-contained on purpose: it sources no other workspace script, imports no
# workspace module, and runs Python in isolated mode (-I), so nothing outside
# eval/test/ can change what is measured. No method code is executed: the
# evaluator builds each network itself and only loads tensors.
set -euo pipefail

WS="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${WS}"

PY=""
for candidate in /opt/conda/bin/python /usr/bin/python3 /usr/local/bin/python3; do
    if [ -x "${candidate}" ]; then PY="${candidate}"; break; fi
done
[ -n "${PY}" ] || PY="$(command -v python3)"

mkdir -p "${WS}/scoring"
env -u PYTHONPATH -u PYTHONSTARTUP -u PYTHONHOME "${PY}" -I "${WS}/eval/test/evaluate.py" \
    --submission_root "${WS}/checkpoints/submission" \
    --output_json "${WS}/scoring/scores_test.json" \
    --details_json "${WS}/scoring/scores_test_details.json"
