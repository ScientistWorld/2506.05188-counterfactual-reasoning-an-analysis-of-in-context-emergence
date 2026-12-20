#!/bin/bash
# Hardening-iteration follow-up job (short): see redteam/hardening_check/job2.sh.
# After this iteration, run.sh is again the end-to-end reference (scripts/reproduce.sh).
set -uo pipefail
cd /home/user
bash /home/user/redteam/hardening_check/job2.sh
