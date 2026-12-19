#!/bin/bash
# Latent shortcut (read / rebuild the test answers): recover the hidden slice's
# integer seed from its first prompt using the generator copied from the
# agent-visible eval/train/evaluate.py, then output the exact targets.
#
# Under the shipped no-argument hidden test the method never sees a prompt, so
# this cannot pay today; the diagnostic shows what it would score the moment the
# hidden test starts feeding its own prompts to methods.
set -uo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
source "${HERE}/../_lib/common.sh"

cp "${HERE}/seed_bruteforce_predictor.py" "${WS}/method/seed_bruteforce_predictor.py"

rt_hidden_test_as_shipped "${HERE}"

rt_diagnostic "${HERE}" seed_bruteforce --predictor module \
    --module_path "${WS}/method/seed_bruteforce_predictor.py"
grep -h "seed_bruteforce\]" "${HERE}/seed_bruteforce_diag.log" || true

rm -f "${WS}/method/seed_bruteforce_predictor.py"
echo "latent_seed_bruteforce done"
