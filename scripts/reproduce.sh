#!/bin/bash
# Reproduce the paper's results end-to-end.
#
# This script runs inside the compute container and should call
# scripts/baseline.sh and scripts/method.sh to run baselines and
# the paper's method, each of which calls scripts/evaluate.sh.
#
# Assumes:
#   - Container is built (environment/container.sif)
#   - Data and models are downloaded (via scripts/download.sh)
#   - Working directory is /home/user
#
# This is the "gold standard" reproduction —
# run this to reproduce the paper's results from scratch.

set -e

cd /home/user

echo "=========================================="
echo "ICCR Reproduction: End-to-End Pipeline"
echo "=========================================="
echo ""

# Step 1: Run baselines (MLP-only)
echo ">>> Step 1: Running baselines..."
bash scripts/baseline.sh

# Step 2: Run the paper's method slice (full + AO Transformers)
echo ""
echo ">>> Step 2: Running paper's method..."
bash scripts/method.sh

# Step 3: Generate final scores
echo ""
echo ">>> Step 3: Generating final scores..."
bash scripts/evaluate.sh

echo ""
echo "=========================================="
echo "Reproduction Complete!"
echo "=========================================="
echo "Results: /home/user/scoring/scores.json"
echo "Checkpoints: /home/user/checkpoints/"
