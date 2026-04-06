#!/bin/bash
# Run baseline experiments for comparison.
#
# Baselines are simple reference methods the paper compares against.
# Implement this only if applicable, i.e. the paper has baselines.
# You do not need to implement all baselines to begin —
# just enough to validate that the evaluation pipeline works
# and provide a reference point.
# Each baseline must be actually run and scored through evaluate.sh.
#
# Usage:
#   bash scripts/baseline.sh

set -e

cd /home/user

# Extract Python packages from tarball if not already extracted
if [ ! -d "/home/user/packages/torch" ]; then
    mkdir -p /home/user/packages
    tar -xf /home/user/packages/pylocal.tar -C /home/user/packages/
fi

# Add Python packages to PYTHONPATH
export PYTHONPATH=/home/user/packages:/home/user:$PYTHONPATH

# Check for GPU
if python3 -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then
    DEVICE="cuda"
else
    DEVICE="cpu"
fi
echo "Using device: $DEVICE"

# Baseline: MLP-only Transformer (should fail at variance level)
# Per the paper: MLP-only cannot perform counterfactual reasoning and stays at Var(Y^CF) ≈ 169
echo "=== Training MLP-only baseline ==="
python3 method/train.py \
    --n_dims 5 \
    --n_positions 50 \
    --d_model 128 \
    --n_layer 6 \
    --n_head 4 \
    --variant mlp \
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
    --exp_name "mlp_only_6l_4h" \
    --seed 42 \
    --device $DEVICE

# Evaluate MLP-only
MLP_CKPT="/home/user/checkpoints/mlp_only_6l_4h/model_final.pt"
if [ -f "$MLP_CKPT" ]; then
    echo "Evaluating MLP-only..."
    python3 eval/evaluate.py \
        --checkpoint "$MLP_CKPT" \
        --n_eval_samples 6400 \
        --batch_size 64 \
        --n_dims 5 \
        --theta_dist uniform \
        --constant_z 14 \
        --output_json /home/user/scoring/scores_mlp.json \
        --seed 42
fi

echo "Baseline training complete!"
