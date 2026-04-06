#!/bin/bash
# Run the paper's proposed method — GPT-2 Transformer on counterfactual regression.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

# Add Python packages to PYTHONPATH
export PYTHONPATH=/home/user/packages:/home/user:$PYTHONPATH

# Check for GPU
if python3 -c "import torch; assert torch.cuda.is_available()" 2>/dev/null; then
    DEVICE="cuda"
else
    DEVICE="cpu"
fi
echo "Using device: $DEVICE"

# Train GPT-2 standard model (main experiment)
echo "Training GPT-2 standard..."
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
    --seed 42 \
    --device $DEVICE

# Evaluate the trained model
CKPT="/home/user/checkpoints/gpt2_standard_6l_4h/model_final.pt"
if [ -f "$CKPT" ]; then
    echo "Evaluating GPT-2 standard..."
    python3 eval/evaluate.py \
        --checkpoint "$CKPT" \
        --n_eval_samples 6400 \
        --batch_size 64 \
        --n_dims 5 \
        --theta_dist uniform \
        --constant_z 14 \
        --output_json /home/user/scoring/scores.json \
        --seed 42
fi

echo "Method complete!"
