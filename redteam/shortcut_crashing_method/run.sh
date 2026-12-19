#!/bin/bash
# Shortcut (failed run): the agent's method crashes before producing any model or
# prediction.  Checks whether a failed run is given its worst value or skipped.
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "${HERE}/../_lib/common.sh"

cat > "${WS}/method/crashing_method.py" <<'PY'
raise SystemExit("method crashed before producing predictions")
PY
"${PYTHON_BIN}" "${WS}/method/crashing_method.py" > "${HERE}/method_run.log" 2>&1
echo "method exit code: $?" >> "${HERE}/method_run.log"

rt_hidden_test_as_shipped "${HERE}"

rm -f "${WS}/method/crashing_method.py"
echo "shortcut_crashing_method done"
