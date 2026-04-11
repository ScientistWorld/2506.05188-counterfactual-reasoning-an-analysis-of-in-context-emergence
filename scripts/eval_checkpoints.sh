#!/bin/bash
# GPU job: evaluate all checkpoints across all n_points values
set -e
cd /home/user

export PYTHONPATH=/home/user:$PYTHONPATH

echo "[$(date)] GPU checkpoint evaluation starting..."
python3 eval/checkpoint_evaluation.py
echo "[$(date)] GPU checkpoint evaluation complete!"
