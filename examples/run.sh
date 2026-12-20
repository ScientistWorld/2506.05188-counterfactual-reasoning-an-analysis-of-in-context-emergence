#!/bin/bash
# Example run.sh — update this file before each job submission.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# Make sure all data, code, and dependencies are already in the
# workspace or baked into the container before submitting.

set -e
cd /home/user

# Example: train one model with the paper's released code and export it to a
# submission slot (see scripts/method.sh for the knobs)
SLOT=gpt2_standard RUN_ID=my_run TRAIN_STEPS=480000 bash scripts/method.sh

# Score everything in checkpoints/submission/ on the visible train slice
bash scripts/evaluate.sh
