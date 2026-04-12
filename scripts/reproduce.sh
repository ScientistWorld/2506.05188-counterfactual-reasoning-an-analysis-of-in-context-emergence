#!/bin/bash
# Reproduce the paper's results end-to-end.
#
# This script runs the benchmark baselines and the official vendored ICCR
# method path. Each component is responsible for writing or merging its own
# scores into the canonical scoring file.

set -euo pipefail

cd /home/user

echo "=========================================="
echo "ICCR Reproduction: End-to-End Pipeline"
echo "=========================================="
echo ""

# Step 1: Run benchmark baselines
echo ">>> Step 1: Running baselines..."
bash scripts/baseline.sh

# Step 2: Run the paper's method slice
echo ""
echo ">>> Step 2: Running paper's method..."
bash scripts/method.sh

echo ""
echo "=========================================="
echo "Reproduction Complete!"
echo "=========================================="
echo "Results: /home/user/scoring/scores.json"
echo "Checkpoints: /home/user/checkpoints/"
