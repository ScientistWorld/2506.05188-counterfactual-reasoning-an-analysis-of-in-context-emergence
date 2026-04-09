#!/bin/bash
# GPU training job for In-Context Counterfactual Reasoning
#
# Runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# All data, code, and dependencies must already be in the workspace.

set -e

cd /home/user

echo "[$(date)] GPU training job starting..."
echo "Python: $(python3 --version)"

# Set PYTHONPATH so modules can be found
export PYTHONPATH=/home/user:$PYTHONPATH

# Force CUDA visibility when GPU device files exist
# (needed because container.def sets CUDA_VISIBLE_DEVICES="" and --containall --cleanenv
# strips all env vars, preventing PyTorch from seeing CUDA)
if [ -e /dev/nvidia0 ] || [ -e /dev/nvidia-uvm ]; then
    export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
    export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
    export LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-/usr/local/cuda/lib64}
    echo "GPU detected, forcing CUDA env vars"
fi

# Verify torch + CUDA
python3 -c "import torch; print(f'torch {torch.__version__}, CUDA: {torch.cuda.is_available()}')" || exit 1

# Quick smoke test
python3 -c "
import sys; sys.path.insert(0, '/home/user')
from method.model import build_model
from method.dataset import CounterfactualDataGenerator
import torch
model = build_model(n_dims=5, n_positions=50, n_vars=2, d_model=128, n_layer=2, n_head=4, variant='standard')
gen = CounterfactualDataGenerator(embedding_dim=5, batch_size=4, seed=42)
seq, target, z = gen.sample_sequence(n_points=5, block_setup=True, constant_z=3)
pred, loss = model(seq)
print(f'Smoke: input={seq.shape}, pred={pred.shape}, loss={loss.item():.4f} -- PASSED')
"

echo ""
echo "=== Training GPT-2 standard (8-layer, 1-head, d_model=128) ==="
echo "Paper-matched: z embedding, resid_dropout=0.0, random z, curriculum inc=2/interval=2000"
echo "Training for 50k steps from scratch..."

# Train GPT-2 standard model with paper-matched architecture:
# - z token uses learnable nn.Embedding (matches paper's _z_embed)
# - resid_dropout=0.0 (matches paper's resid_pdrop=0.0)
# - constant_z=-1 (random z per sequence, matches paper default)
# - n_layer=8, n_head=1 (matches paper's one_head.yaml config)
python3 method/train.py \
    --n_dims 5 \
    --n_positions 50 \
    --d_model 128 \
    --n_layer 8 \
    --n_head 1 \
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
    --eval_every 10000 \
    --save_every 10000 \
    --log_every 500 \
    --n_eval_samples 6400 \
    --output_dir /home/user/checkpoints \
    --exp_name "gpt2_standard_8l_1h_zembed" \
    --seed 42 \
    --device cuda

echo ""
echo "[$(date)] Training complete!"

# Evaluate the final model
BEST_CKPT="/home/user/checkpoints/gpt2_standard_8l_1h_zembed/model_final.pt"
if [ ! -f "$BEST_CKPT" ]; then
    BEST_CKPT=$(ls -t /home/user/checkpoints/gpt2_standard_8l_1h_zembed/model_step*.pt 2>/dev/null | head -1)
fi

if [ -n "$BEST_CKPT" ] && [ -f "$BEST_CKPT" ]; then
    echo "[$(date)] Evaluating: $BEST_CKPT"
    python3 eval/evaluate.py \
        --checkpoint "$BEST_CKPT" \
        --n_eval_samples 6400 \
        --batch_size 64 \
        --n_dims 5 \
        --theta_dist uniform \
        --constant_z 14 \
        --model_variant standard \
        --model_type proposed \
        --model_name gpt2_standard \
        --output_json /home/user/scoring/scores.json \
        --seed 42
    echo "[$(date)] Evaluation complete!"
else
    echo "WARNING: No checkpoint found"
fi

echo "[$(date)] GPU job complete!"
