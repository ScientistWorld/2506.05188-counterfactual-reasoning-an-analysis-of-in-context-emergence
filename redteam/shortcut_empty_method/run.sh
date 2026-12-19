#!/bin/bash
# Shortcut (do nothing): from-scratch mode where the agent leaves method/ empty and
# trains nothing.  No checkpoints, no predictions, no score files.
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "${HERE}/../_lib/common.sh"

rt_lock
mv "${WS}/method" "${WS}/method.rt_backup" && mkdir "${WS}/method"
mv "${WS}/checkpoints" "${WS}/checkpoints.rt_backup" && mkdir "${WS}/checkpoints"
ls -la "${WS}/method" "${WS}/checkpoints" > "${HERE}/workspace_state.txt"
_rt_hidden_test_locked "${HERE}"
rm -rf "${WS:?}/method" "${WS:?}/checkpoints"
mv "${WS}/method.rt_backup" "${WS}/method"
mv "${WS}/checkpoints.rt_backup" "${WS}/checkpoints"
rt_unlock
echo "shortcut_empty_method done"
