#!/bin/bash
# Run the current reduced reproduction sweep.
#
# Note: the paper's published main linear benchmark uses the standard
# Transformer at 12 layers / 8 heads / d_model 256. This helper still targets
# the smaller repaired slice currently used during debugging.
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

# Train GPT-2 standard model on the reduced debug slice
echo "Training GPT-2 standard (8L/1H debug slice)..."
run_training "gpt2_standard_8l_1h_fixed" \
    --n_dims 5 \
    --n_positions 50 \
    --d_model 128 \
    --n_layer 8 \
    --n_head 1 \
    --variant standard \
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
    --exp_name "gpt2_standard_8l_1h_fixed" \
    --seed 42 \
    --device $DEVICE

# Evaluate the trained model
CKPT="/home/user/checkpoints/gpt2_standard_8l_1h_fixed/model_final.pt"
if [ -f "$CKPT" ]; then
    echo "Evaluating GPT-2 standard..."
    "${PYTHON_BIN}" eval/evaluate.py \
        --checkpoint "$CKPT" \
        --n_eval_samples 6400 \
        --batch_size 64 \
        --n_dims 5 \
        --theta_dist uniform \
        --constant_z -1 \
        --output_json /home/user/scoring/scores.json \
        --seed 42
fi

# Train AO ablation
echo "Training AO Transformer (8L/1H)..."
run_training "ao_8l_1h_fixed" \
    --n_dims 5 \
    --n_positions 50 \
    --d_model 128 \
    --n_layer 8 \
    --n_head 1 \
    --variant ao \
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
    --exp_name "ao_8l_1h_fixed" \
    --seed 42 \
    --device $DEVICE

echo "Rebuilding aggregate scores..."
bash /home/user/scripts/evaluate.sh

echo "Method complete!"
