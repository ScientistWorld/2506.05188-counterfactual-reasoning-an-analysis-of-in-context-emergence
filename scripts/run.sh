#!/bin/bash
# TEMPORARY (redteam iteration): runs the redteam audit. Restored from git afterwards.
set -uo pipefail
cd /home/user
export JOB_START=$(date +%s)
bash /home/user/redteam/run_all.sh
