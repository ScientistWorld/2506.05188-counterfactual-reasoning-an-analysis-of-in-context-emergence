#!/bin/bash
# GPU training job: Remaining models (AO depth variants)
# Trains: AO 4L/1H, AO 2L/1H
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
# AO 4-layer 1-head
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

if [ -f "/home/user/checkpoints/ao_4l_1h/model_final.pt" ]; then
    echo "[$(date)] Evaluating ao_4l_1h..."
    python3 eval/evaluate.py \
        --checkpoint /home/user/checkpoints/ao_4l_1h/model_final.pt \
        --n_eval_samples 6400 --batch_size 64 \
        --n_dims 5 --theta_dist uniform \
        --transformation addlin --constant_z 14 \
        --model_variant ao --model_name ao_4layer_1head \
        --experiment attention_ablation \
        --output_json /home/user/scoring/scores_ao_depth.json
    echo "[$(date)] ao_4l_1h done"
fi

# ============================================================
# AO 2-layer 1-head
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

if [ -f "/home/user/checkpoints/ao_2l_1h/model_final.pt" ]; then
    echo "[$(date)] Evaluating ao_2l_1h..."
    python3 eval/evaluate.py \
        --checkpoint /home/user/checkpoints/ao_2l_1h/model_final.pt \
        --n_eval_samples 6400 --batch_size 64 \
        --n_dims 5 --theta_dist uniform \
        --transformation addlin --constant_z 14 \
        --model_variant ao --model_name ao_2layer_1head \
        --experiment attention_ablation \
        --output_json /home/user/scoring/scores_ao_depth.json
    echo "[$(date)] ao_2l_1h done"
fi

# ============================================================
# Merge into scores.json
# ============================================================
echo ""
echo "[$(date)] Merging..."
python3 -c "
import json, os

# Load base scores.json
with open('/home/user/scoring/scores.json') as f:
    scores = json.load(f)

# Merge each intermediate file
for path in ['/home/user/scoring/scores_ao_depth.json']:
    if os.path.exists(path):
        data = json.load(open(path))
        for exp, methods in data.items():
            if exp not in scores:
                scores[exp] = {}
            for method, metrics in methods.items():
                scores[exp][method] = metrics
        print(f'  Merged {path}')

with open('/home/user/scoring/scores.json', 'w') as f:
    json.dump(scores, f, indent=2)
print('scores.json updated!')
"

echo "[$(date)] Done!"
