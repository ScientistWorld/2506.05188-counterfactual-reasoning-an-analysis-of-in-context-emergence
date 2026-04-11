#!/bin/bash
# Ablation experiments: Attention-Only and MLP-only
# Trains and evaluates: AO (attention-only) and MLP models
set -e
cd /home/user

export PYTHONPATH=/home/user:$PYTHONPATH

echo "=========================================="
echo "Running Ablation Experiments"
echo "=========================================="

# ============================================================
# Experiment 1: Attention-Only (AO) Transformer
# Paper: 8-layer, 1-head, attention-only
# ============================================================
echo ""
echo "=== Experiment 1: AO 8-layer 1-head ==="
python3 method/train.py \
    --n_dims 5 --n_positions 50 --d_model 128 \
    --n_layer 8 --n_head 1 \
    --variant ao \
    --theta_dist uniform --transformation addlin \
    --constant_z -1 --resid_dropout 0.0 \
    --train_steps 50000 --batch_size 64 \
    --learning_rate 0.0001 --weight_decay 0.01 \
    --warmup_steps 500 \
    --eval_every 10000 --save_every 10000 \
    --log_every 500 \
    --n_eval_samples 6400 \
    --output_dir /home/user/checkpoints \
    --exp_name "ao_8l_1h" \
    --seed 42 --device cuda

CKPT="/home/user/checkpoints/ao_8l_1h/model_final.pt"
if [ -f "$CKPT" ]; then
    python3 eval/evaluate.py \
        --checkpoint "$CKPT" \
        --n_eval_samples 6400 --batch_size 64 \
        --n_dims 5 --theta_dist uniform \
        --transformation addlin \
        --constant_z -1 \
        --model_variant ao \
        --model_name ao_8layer_1head \
        --output_json /home/user/scoring/scores_ao.json
    echo "AO model complete!"
fi

# ============================================================
# Experiment 2: MLP-only (baseline — should fail)
# ============================================================
echo ""
echo "=== Experiment 2: MLP-only baseline ==="
python3 method/train.py \
    --n_dims 5 --n_positions 50 --d_model 128 \
    --n_layer 8 --n_head 1 \
    --variant mlp \
    --theta_dist uniform --transformation addlin \
    --constant_z -1 --resid_dropout 0.0 \
    --train_steps 50000 --batch_size 64 \
    --learning_rate 0.0001 --weight_decay 0.01 \
    --warmup_steps 500 \
    --eval_every 10000 --save_every 10000 \
    --log_every 500 \
    --n_eval_samples 6400 \
    --output_dir /home/user/checkpoints \
    --exp_name "mlp_only_8l" \
    --seed 42 --device cuda

CKPT="/home/user/checkpoints/mlp_only_8l/model_final.pt"
if [ -f "$CKPT" ]; then
    python3 eval/evaluate.py \
        --checkpoint "$CKPT" \
        --n_eval_samples 6400 --batch_size 64 \
        --n_dims 5 --theta_dist uniform \
        --transformation addlin \
        --constant_z -1 \
        --model_variant mlp \
        --model_type baseline \
        --model_name mlp_only \
        --output_json /home/user/scoring/scores_mlp.json
    echo "MLP-only model complete!"
fi

# ============================================================
# Merge all scores into final scores.json
# ============================================================
echo ""
echo "=== Rebuilding final scores.json ==="
bash /home/user/scripts/evaluate.sh

echo ""
echo "=========================================="
echo "Ablation experiments complete!"
echo "=========================================="
