#!/bin/bash
# Run the paper's main linear-regression method.
#
# This script targets the published standard Transformer setting from the paper:
# 12 layers, 8 heads, hidden size 256, trained for 50k steps on the additive
# counterfactual regression benchmark.
#
# Usage:
#   bash scripts/method.sh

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

run_training() {
    local exp_name="$1"
    shift
    local final_ckpt="/home/user/checkpoints/${exp_name}/model_final.pt"
    if [ -f "$final_ckpt" ]; then
        echo "Skipping ${exp_name}; checkpoint already exists."
        return 0
    fi
    "${PYTHON_BIN}" method/train.py "$@"
}

# Train the main GPT-2 standard model from the paper.
echo "Training GPT-2 standard (12L/8H main setting)..."
run_training "gpt2_standard_12l_8h_main" \
    --n_dims 5 \
    --n_positions 50 \
    --d_model 256 \
    --n_layer 12 \
    --n_head 8 \
    --variant standard \
    --theta_dist uniform \
    --transformation addlin \
    --constant_z -1 \
    --resid_dropout 0.0 \
    --train_steps 50000 \
    --batch_size 64 \
    --learning_rate 0.0001 \
    --weight_decay 0.01 \
    --warmup_steps 500 \
    --eval_every 2000 \
    --save_every 10000 \
    --log_every 500 \
    --n_eval_samples 6400 \
    --output_dir /home/user/checkpoints \
    --exp_name "gpt2_standard_12l_8h_main" \
    --seed 42 \
    --device $DEVICE

# Evaluate the trained model.
CKPT="/home/user/checkpoints/gpt2_standard_12l_8h_main/model_final.pt"
if [ -f "$CKPT" ]; then
    echo "Evaluating GPT-2 standard..."
    "${PYTHON_BIN}" eval/evaluate.py \
        --checkpoint "$CKPT" \
        --n_eval_samples 6400 \
        --batch_size 64 \
        --n_dims 5 \
        --theta_dist uniform \
        --transformation addlin \
        --constant_z -1 \
        --model_variant standard \
        --model_name gpt2_standard \
        --experiment counterfactual_regression_main \
        --output_json /home/user/scoring/scores.json \
        --seed 42
fi

echo "Method complete!"
