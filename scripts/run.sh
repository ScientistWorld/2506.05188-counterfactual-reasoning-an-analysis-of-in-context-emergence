#!/bin/bash
# GPU training job: Ablation experiments
# Trains and evaluates: Attention-Only and MLP-only models
set -e
cd /home/user

echo "[$(date)] GPU training job starting..."
echo "Python: $(python3 --version)"

export PYTHONPATH=/home/user:$PYTHONPATH

if [ -e /dev/nvidia0 ] || [ -e /dev/nvidia-uvm ]; then
    export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
    export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
    export LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-/usr/local/cuda/lib64}
    echo "GPU detected, forcing CUDA env vars"
fi

python3 -c "import torch; print(f'torch {torch.__version__}, CUDA: {torch.cuda.is_available()}')" || exit 1

# Quick smoke test
python3 -c "
import sys; sys.path.insert(0, '/home/user')
from method.model import build_model
from method.dataset import CounterfactualDataGenerator
model = build_model(n_dims=5, n_positions=50, n_vars=2, d_model=128, n_layer=2, n_head=4, variant='standard')
gen = CounterfactualDataGenerator(embedding_dim=5, batch_size=4, seed=42)
seq, target, z = gen.sample_sequence(n_points=5, block_setup=True, constant_z=3)
pred, loss = model(seq)
print(f'Smoke: input={seq.shape}, pred={pred.shape}, loss={loss.item():.4f} -- PASSED')
"

# ============================================================
# Experiment 1: Attention-Only (AO) Transformer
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
    echo "[$(date)] AO evaluation complete!"
fi

# ============================================================
# Experiment 2: MLP-only baseline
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
    echo "[$(date)] MLP evaluation complete!"
fi

# ============================================================
# Merge all results into scores.json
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
print('scores.json updated!')
"

echo "[$(date)] Ablation job complete!"
