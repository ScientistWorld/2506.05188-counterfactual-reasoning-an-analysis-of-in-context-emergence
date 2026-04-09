#!/bin/bash
# GPU job: train attention-only (AO) Transformer and MLP-only baseline
# These are key ablation experiments from the paper
set -e
cd /home/user

if [ -e /dev/nvidia0 ] || [ -e /dev/nvidia-uvm ]; then
    export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
    export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
    export LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-/usr/local/cuda/lib64}
fi

export PYTHONPATH=/home/user:$PYTHONPATH

echo "[$(date)] GPU training job starting..."
python3 -c "import torch; print(f'torch {torch.__version__}, CUDA: {torch.cuda.is_available()}')" || exit 1

# ============================================================
# Train Attention-Only (AO) Transformer: 8-layer, 1-head
# This tests whether attention alone (without MLP) can do CF reasoning
# ============================================================
echo ""
echo "=== Training AO 8-layer 1-head ==="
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

# Evaluate AO model
AO_CKPT="/home/user/checkpoints/ao_8l_1h/model_final.pt"
if [ -f "$AO_CKPT" ]; then
    echo "[$(date)] Evaluating AO model..."
    python3 eval/evaluate.py \
        --checkpoint "$AO_CKPT" \
        --n_eval_samples 6400 --batch_size 64 \
        --n_dims 5 --theta_dist uniform \
        --transformation addlin --constant_z 14 \
        --model_variant ao --model_name ao_8layer_1head \
        --output_json /home/user/scoring/scores_ao.json
fi

# ============================================================
# Train MLP-only baseline: 8-layer
# This tests whether MLP alone can do CF reasoning (should fail ~169)
# ============================================================
echo ""
echo "=== Training MLP-only 8-layer ==="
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

MLP_CKPT="/home/user/checkpoints/mlp_only_8l/model_final.pt"
if [ -f "$MLP_CKPT" ]; then
    echo "[$(date)] Evaluating MLP model..."
    python3 eval/evaluate.py \
        --checkpoint "$MLP_CKPT" \
        --n_eval_samples 6400 --batch_size 64 \
        --n_dims 5 --theta_dist uniform \
        --transformation addlin --constant_z 14 \
        --model_variant mlp --model_type baseline \
        --model_name mlp_only \
        --output_json /home/user/scoring/scores_mlp.json
fi

# ============================================================
# Merge into final scores.json
# ============================================================
echo ""
echo "[$(date)] Merging results..."
python3 -c "
import json, os

base = {
    'counterfactual_regression_main': {
        'gpt2_standard': {'mse': 0.0056776112923398615, 'log_mse': -5.1712246642140425}
    }
}

files = {
    'ao_8layer_1head': '/home/user/scoring/scores_ao.json',
    'mlp_only': '/home/user/scoring/scores_mlp.json',
}

for name, path in files.items():
    if os.path.exists(path):
        data = json.load(open(path))
        for exp, methods in data.items():
            if exp not in base:
                base[exp] = {}
            for method, metrics in methods.items():
                base[exp][method] = metrics
        print(f'  Added {name}')
    else:
        print(f'  Missing: {name}')

with open('/home/user/scoring/scores.json', 'w') as f:
    json.dump(base, f, indent=2)
print('Final scores.json written!')
"

echo "[$(date)] GPU job complete!"
