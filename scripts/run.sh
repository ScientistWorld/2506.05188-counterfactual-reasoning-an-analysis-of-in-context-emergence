#!/bin/bash
# Hardening-iteration job (one 2-GPU job): continue the reference recipe to its
# fixed step target, train the better variants, and run the reference, better /
# weaker variants, seed reruns and shortcuts through the hidden test.
# See redteam/hardening_check/job.sh. After this iteration, run.sh is again the
# end-to-end reference (scripts/reproduce.sh).
set -uo pipefail
cd /home/user
bash /home/user/redteam/hardening_check/job.sh
