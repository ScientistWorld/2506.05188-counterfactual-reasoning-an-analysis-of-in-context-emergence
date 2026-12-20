#!/bin/bash
# End-to-end reference: train every scored model with the paper's released
# ICCR code, export the submission, and score it on the train slice and the
# hidden test (see scripts/reproduce.sh). Resumable: resubmit if stopped.
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
bash "${REPO_ROOT}/scripts/reproduce.sh"
