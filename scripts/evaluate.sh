#!/bin/bash
# Standard evaluation entry point for development.
#
# Runs the visible train-slice evaluator on every submission slot under
# checkpoints/submission/ (see briefing/evaluation.md for the submission
# format) and copies the result to scoring/scores.json. The hidden test uses
# the same interface on prompts only eval/test/ can generate.
#
#   bash scripts/evaluate.sh                      # all slots
#   bash scripts/evaluate.sh --slots gpt2_standard
set -euo pipefail

WS="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
bash "${WS}/scripts/evaluate_train.sh" "$@"
cp "${WS}/scoring/scores_train.json" "${WS}/scoring/scores.json"
echo "Wrote ${WS}/scoring/scores.json (train slice)."
