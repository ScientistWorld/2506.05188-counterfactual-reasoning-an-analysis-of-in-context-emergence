#!/bin/bash
# Job script for In-Context Counterfactual Reasoning training
#
# Runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# All data, code, and dependencies must already be in the workspace
# before submitting.

set -e

cd /home/user

# Python packages are installed in the container overlay via setup.sh.
# The overlay has torch, numpy, scipy, transformers, pandas, funcy, tqdm.

echo "[$(date)] Python packages ready. Running training..."

# Full training: GPT-2 standard on counterfactual regression
python3 method/train.py \
    --n_dims 5 \
    --n_positions 50 \
    --d_model 128 \
    --n_layer 6 \
    --n_head 4 \
    --variant standard \
    --theta_dist uniform \
    --transformation addlin \
    --constant_z 14 \
    --train_steps 50000 \
    --batch_size 64 \
    --learning_rate 0.0001 \
    --weight_decay 0.01 \
    --eval_every 2000 \
    --save_every 10000 \
    --log_every 500 \
    --n_eval_samples 6400 \
    --output_dir /home/user/checkpoints \
    --exp_name "gpt2_standard_6l_4h" \
    --seed 42

echo "[$(date)] Training complete!"
