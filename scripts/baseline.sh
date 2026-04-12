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

export PYTHONPATH=/home/user:$PYTHONPATH
source /home/user/scripts/python_env.sh

# Check for GPU
if "${PYTHON_BIN}" -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then
    DEVICE="cuda"
else
    DEVICE="cpu"
fi
echo "Using device: $DEVICE"

# Closed-form reference baseline for the additive linear SCM.
echo "=== Evaluating closed-form OLS baseline ==="
"${PYTHON_BIN}" baseline/ols.py \
    --n_points 35 \
    --n_eval_samples 6400 \
    --batch_size 64 \
    --n_dims 5 \
    --theta_dist uniform \
    --transformation addlin \
    --constant_z -1 \
    --seed 42 \
    --output_json /home/user/tmp/ols_baseline_scores.json

# Baseline: MLP-only Transformer ablation from Figure 3a.
# The paper reports this model near the variance baseline because it cannot
# perform the required counterfactual reasoning from context.
echo "=== Training MLP-only baseline (8L/1H ablation) ==="
"${PYTHON_BIN}" method/train.py \
    --n_dims 5 \
    --n_positions 50 \
    --d_model 128 \
    --n_layer 8 \
    --n_head 1 \
    --variant mlp \
    --theta_dist uniform \
    --transformation addlin \
    --constant_z -1 \
    --train_steps 50000 \
    --batch_size 64 \
    --learning_rate 0.0001 \
    --weight_decay 0.01 \
    --eval_every 2000 \
    --save_every 10000 \
    --log_every 500 \
    --n_eval_samples 6400 \
    --output_dir /home/user/checkpoints \
    --exp_name "mlp_only_8l_1h_ablation" \
    --seed 42 \
    --device $DEVICE

# Evaluate MLP-only
MLP_CKPT="/home/user/checkpoints/mlp_only_8l_1h_ablation/model_final.pt"
if [ -f "$MLP_CKPT" ]; then
    echo "Evaluating MLP-only..."
    "${PYTHON_BIN}" eval/evaluate.py \
        --checkpoint "$MLP_CKPT" \
        --n_eval_samples 6400 \
        --batch_size 64 \
        --n_dims 5 \
        --theta_dist uniform \
        --constant_z -1 \
        --model_variant mlp \
        --model_name mlp_only \
        --experiment attention_ablation \
        --output_json /home/user/scoring/scores_mlp_fixed.json \
        --seed 42
fi

echo "Baseline training complete!"
