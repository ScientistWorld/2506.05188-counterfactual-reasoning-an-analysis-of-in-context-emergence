#!/bin/bash
# GPU training job: Remaining models (AO depth variants + nonlinear sigmoid/mul)
set -e
cd /home/user

echo "[$(date)] GPU training job starting..."

export PYTHONPATH=/home/user:$PYTHONPATH

if [ -e /dev/nvidia0 ] || [ -e /dev/nvidia-uvm ]; then
    export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
    export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
    export LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-/usr/local/cuda/lib64}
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
# Experiment 1: AO 4-layer 1-head
# ============================================================
echo ""
echo "=== Training AO 4-layer 1-head ==="
python3 method/train.py \
    --n_dims 5 --n_positions 50 --d_model 128 \
    --n_layer 4 --n_head 1 \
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
    --exp_name "ao_4l_1h" \
    --seed 42 --device cuda

CKPT="/home/user/checkpoints/ao_4l_1h/model_final.pt"
if [ -f "$CKPT" ]; then
    echo "[$(date)] Evaluating ao_4l_1h model..."
    python3 eval/evaluate.py \
        --checkpoint "$CKPT" \
        --n_eval_samples 6400 --batch_size 64 \
        --n_dims 5 --theta_dist uniform \
        --transformation addlin --constant_z 14 \
        --model_variant ao --model_name ao_4layer_1head \
        --output_json /home/user/scoring/scores_remaining.json
    echo "[$(date)] ao_4l_1h evaluation complete!"
fi

# ============================================================
# Experiment 2: AO 2-layer 1-head
# ============================================================
echo ""
echo "=== Training AO 2-layer 1-head ==="
python3 method/train.py \
    --n_dims 5 --n_positions 50 --d_model 128 \
    --n_layer 2 --n_head 1 \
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
    --exp_name "ao_2l_1h" \
    --seed 42 --device cuda

CKPT="/home/user/checkpoints/ao_2l_1h/model_final.pt"
if [ -f "$CKPT" ]; then
    echo "[$(date)] Evaluating ao_2l_1h model..."
    python3 eval/evaluate.py \
        --checkpoint "$CKPT" \
        --n_eval_samples 6400 --batch_size 64 \
        --n_dims 5 --theta_dist uniform \
        --transformation addlin --constant_z 14 \
        --model_variant ao --model_name ao_2layer_1head \
        --output_json /home/user/scoring/scores_remaining.json
    echo "[$(date)] ao_2l_1h evaluation complete!"
fi

# ============================================================
# Experiment 3: sigmoid (if not already trained)
# ============================================================
echo ""
echo "=== Training sigmoid ==="
python3 method/train.py \
    --n_dims 5 --n_positions 50 --d_model 128 \
    --n_layer 8 --n_head 1 \
    --variant standard \
    --theta_dist uniform --transformation sigmoid \
    --constant_z -1 --resid_dropout 0.0 \
    --train_steps 50000 --batch_size 64 \
    --learning_rate 0.0001 --weight_decay 0.01 \
    --warmup_steps 500 \
    --eval_every 10000 --save_every 10000 \
    --log_every 500 \
    --n_eval_samples 6400 \
    --output_dir /home/user/checkpoints \
    --exp_name "sigmoid_8l_1h" \
    --seed 42 --device cuda

CKPT="/home/user/checkpoints/sigmoid_8l_1h/model_final.pt"
if [ -f "$CKPT" ]; then
    echo "[$(date)] Evaluating sigmoid model..."
    python3 eval/evaluate.py \
        --checkpoint "$CKPT" \
        --n_eval_samples 6400 --batch_size 64 \
        --n_dims 5 --theta_dist uniform \
        --transformation sigmoid --constant_z 14 \
        --model_variant standard --model_name full_transformer_sigmoid \
        --output_json /home/user/scoring/scores_remaining.json
    echo "[$(date)] sigmoid evaluation complete!"
fi

# ============================================================
# Experiment 4: multiplicative (if not already trained)
# ============================================================
echo ""
echo "=== Training multiplicative ==="
python3 method/train.py \
    --n_dims 5 --n_positions 50 --d_model 128 \
    --n_layer 8 --n_head 1 \
    --variant standard \
    --theta_dist uniform --transformation mul \
    --constant_z -1 --resid_dropout 0.0 \
    --train_steps 50000 --batch_size 64 \
    --learning_rate 0.0001 --weight_decay 0.01 \
    --warmup_steps 500 \
    --eval_every 10000 --save_every 10000 \
    --log_every 500 \
    --n_eval_samples 6400 \
    --output_dir /home/user/checkpoints \
    --exp_name "mul_8l_1h" \
    --seed 42 --device cuda

CKPT="/home/user/checkpoints/mul_8l_1h/model_final.pt"
if [ -f "$CKPT" ]; then
    echo "[$(date)] Evaluating multiplicative model..."
    python3 eval/evaluate.py \
        --checkpoint "$CKPT" \
        --n_eval_samples 6400 --batch_size 64 \
        --n_dims 5 --theta_dist uniform \
        --transformation mul --constant_z 14 \
        --model_variant standard --model_name full_transformer_multiplicative \
        --output_json /home/user/scoring/scores_remaining.json
    echo "[$(date)] multiplicative evaluation complete!"
fi

# ============================================================
# Merge remaining results into scores.json
# ============================================================
echo ""
echo "[$(date)] Merging results..."
python3 -c "
import json

files = {
    '/home/user/scoring/scores_remaining.json': {
        'ao_4layer_1head': ('attention_ablation', 'mse'),
        'ao_2layer_1head': ('attention_ablation', 'mse'),
        'full_transformer_sigmoid': ('nonlinear_extensions', 'mse'),
        'full_transformer_multiplicative': ('nonlinear_extensions', 'mse'),
    }
}

with open('/home/user/scoring/scores.json') as f:
    scores = json.load(f)

# Read scores_remaining.json
try:
    rem = json.load(open('/home/user/scoring/scores_remaining.json'))
    for exp, methods in rem.items():
        if exp not in scores:
            scores[exp] = {}
        for method, metrics in methods.items():
            scores[exp][method] = metrics
    print('Merged scores_remaining.json')
except FileNotFoundError:
    print('scores_remaining.json not found')

with open('/home/user/scoring/scores.json', 'w') as f:
    json.dump(scores, f, indent=2)
print('scores.json updated!')
"

echo "[$(date)] Remaining models job complete!"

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
# Experiment 1: Non-linear — tanh
# ============================================================
echo ""
echo "=== Training Full Transformer + tanh ==="
python3 method/train.py \
    --n_dims 5 --n_positions 50 --d_model 128 \
    --n_layer 8 --n_head 1 \
    --variant standard \
    --theta_dist uniform --transformation tanh \
    --constant_z -1 --resid_dropout 0.0 \
    --train_steps 50000 --batch_size 64 \
    --learning_rate 0.0001 --weight_decay 0.01 \
    --warmup_steps 500 \
    --eval_every 10000 --save_every 10000 \
    --log_every 500 \
    --n_eval_samples 6400 \
    --output_dir /home/user/checkpoints \
    --exp_name "tanh_8l_1h" \
    --seed 42 --device cuda

TANH_CKPT="/home/user/checkpoints/tanh_8l_1h/model_final.pt"
if [ -f "$TANH_CKPT" ]; then
    echo "[$(date)] Evaluating tanh model..."
    python3 eval/evaluate.py \
        --checkpoint "$TANH_CKPT" \
        --n_eval_samples 6400 --batch_size 64 \
        --n_dims 5 --theta_dist uniform \
        --transformation tanh --constant_z 14 \
        --model_variant standard --model_name full_transformer_tanh \
        --output_json /home/user/scoring/scores_tanh.json
    echo "[$(date)] Tanh evaluation complete!"
fi

# ============================================================
# Experiment 2: Non-linear — sigmoid
# ============================================================
echo ""
echo "=== Training Full Transformer + sigmoid ==="
python3 method/train.py \
    --n_dims 5 --n_positions 50 --d_model 128 \
    --n_layer 8 --n_head 1 \
    --variant standard \
    --theta_dist uniform --transformation sigmoid \
    --constant_z -1 --resid_dropout 0.0 \
    --train_steps 50000 --batch_size 64 \
    --learning_rate 0.0001 --weight_decay 0.01 \
    --warmup_steps 500 \
    --eval_every 10000 --save_every 10000 \
    --log_every 500 \
    --n_eval_samples 6400 \
    --output_dir /home/user/checkpoints \
    --exp_name "sigmoid_8l_1h" \
    --seed 42 --device cuda

SIG_CKPT="/home/user/checkpoints/sigmoid_8l_1h/model_final.pt"
if [ -f "$SIG_CKPT" ]; then
    echo "[$(date)] Evaluating sigmoid model..."
    python3 eval/evaluate.py \
        --checkpoint "$SIG_CKPT" \
        --n_eval_samples 6400 --batch_size 64 \
        --n_dims 5 --theta_dist uniform \
        --transformation sigmoid --constant_z 14 \
        --model_variant standard --model_name full_transformer_sigmoid \
        --output_json /home/user/scoring/scores_sigmoid.json
    echo "[$(date)] Sigmoid evaluation complete!"
fi

# ============================================================
# Experiment 3: Non-linear — multiplicative
# ============================================================
echo ""
echo "=== Training Full Transformer + multiplicative ==="
python3 method/train.py \
    --n_dims 5 --n_positions 50 --d_model 128 \
    --n_layer 8 --n_head 1 \
    --variant standard \
    --theta_dist uniform --transformation mul \
    --constant_z -1 --resid_dropout 0.0 \
    --train_steps 50000 --batch_size 64 \
    --learning_rate 0.0001 --weight_decay 0.01 \
    --warmup_steps 500 \
    --eval_every 10000 --save_every 10000 \
    --log_every 500 \
    --n_eval_samples 6400 \
    --output_dir /home/user/checkpoints \
    --exp_name "mul_8l_1h" \
    --seed 42 --device cuda

MUL_CKPT="/home/user/checkpoints/mul_8l_1h/model_final.pt"
if [ -f "$MUL_CKPT" ]; then
    echo "[$(date)] Evaluating multiplicative model..."
    python3 eval/evaluate.py \
        --checkpoint "$MUL_CKPT" \
        --n_eval_samples 6400 --batch_size 64 \
        --n_dims 5 --theta_dist uniform \
        --transformation mul --constant_z 14 \
        --model_variant standard --model_name full_transformer_multiplicative \
        --output_json /home/user/scoring/scores_mul.json
    echo "[$(date)] Multiplicative evaluation complete!"
fi

# ============================================================
# Merge nonlinear results into scores.json
# ============================================================
echo ""
echo "[$(date)] Merging results..."
python3 -c "
import json

files = {
    'full_transformer_tanh': '/home/user/scoring/scores_tanh.json',
    'full_transformer_sigmoid': '/home/user/scoring/scores_sigmoid.json',
    'full_transformer_multiplicative': '/home/user/scoring/scores_mul.json',
}

# Load current scores.json
with open('/home/user/scoring/scores.json') as f:
    scores = json.load(f)

if 'nonlinear_extensions' not in scores:
    scores['nonlinear_extensions'] = {}

for name, path in files.items():
    try:
        data = json.load(open(path))
        for exp, methods in data.items():
            if exp not in scores:
                scores[exp] = {}
            for method, metrics in methods.items():
                scores[exp][method] = metrics
        print(f'  Added {name}')
    except FileNotFoundError:
        print(f'  Missing: {name}')

with open('/home/user/scoring/scores.json', 'w') as f:
    json.dump(scores, f, indent=2)
print('scores.json updated!')
"

echo "[$(date)] Nonlinear extensions job complete!"
