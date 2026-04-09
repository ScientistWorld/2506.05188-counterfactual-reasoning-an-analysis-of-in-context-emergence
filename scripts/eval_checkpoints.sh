#!/bin/bash
# GPU job: evaluate all checkpoints across all n_points values
set -e
cd /home/user

if [ -e /dev/nvidia0 ] || [ -e /dev/nvidia-uvm ]; then
    export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
    export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
    export LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-/usr/local/cuda/lib64}
fi

export PYTHONPATH=/home/user:$PYTHONPATH

echo "[$(date)] GPU checkpoint evaluation starting..."
python3 eval/checkpoint_evaluation.py
echo "[$(date)] GPU checkpoint evaluation complete!"
