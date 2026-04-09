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
    echo "GPU detected, forcing CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
fi

# Also set these for PyTorch CUDA detection
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-/usr/local/cuda/lib64}

# Verify torch is available
if ! python3 -c "import torch; print(f'torch {torch.__version__}, CUDA: {torch.cuda.is_available()}')" 2>/dev/null; then
    echo "ERROR: torch not installed! Check overlay.img setup."
    exit 1
fi

# Verify other deps
python3 -c "import numpy, scipy; print('numpy/scipy OK')" 2>/dev/null || echo "WARNING: numpy/scipy not found"

# Quick smoke test
python3 -c "
import sys
sys.path.insert(0, '/home/user')
from method.model import build_model
from method.dataset import CounterfactualDataGenerator
import torch

model = build_model(n_dims=5, n_positions=50, n_vars=2, d_model=128, n_layer=2, n_head=4, variant='standard')
gen = CounterfactualDataGenerator(embedding_dim=5, batch_size=4, seed=42)
seq, target, z = gen.sample_sequence(n_points=5, block_setup=True, constant_z=3)
pred, loss = model(seq)
print(f'Smoke test: input shape={seq.shape}, pred shape={pred.shape}, loss={loss.item():.4f}')
print('Smoke test PASSED')
" && echo "Environment OK"

# Check device
python3 -c "import torch; print('CUDA available:', torch.cuda.is_available())"

echo ""
echo "=== Training GPT-2 standard (6-layer, 4-head, d_model=128) ==="
echo "Training for 100k steps..."

# Train GPT-2 standard model
# Resume from step 40k checkpoint if available, otherwise start fresh
CKPT_40K="/home/user/checkpoints/gpt2_standard_6l_4h/model_step40000.pt"
RESUME_ARG=""
if [ -f "$CKPT_40K" ]; then
    echo "Found checkpoint at step 40k, resuming..."
    RESUME_ARG="--resume_from $CKPT_40K"
fi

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
    --train_steps 100000 \
    --batch_size 64 \
    --learning_rate 0.0001 \
    --weight_decay 0.01 \
    --warmup_steps 500 \
    --eval_every 5000 \
    --save_every 10000 \
    --log_every 500 \
    --n_eval_samples 6400 \
    --output_dir /home/user/checkpoints \
    --exp_name "gpt2_standard_6l_4h" \
    --seed 42 \
    --device cuda \
    $RESUME_ARG

echo ""
echo "[$(date)] Training complete!"

# Find the best checkpoint to evaluate
# Prefer the final model, otherwise use step 40k
BEST_CKPT="/home/user/checkpoints/gpt2_standard_6l_4h/model_final.pt"
if [ ! -f "$BEST_CKPT" ]; then
    BEST_CKPT="/home/user/checkpoints/gpt2_standard_6l_4h/model_step100000.pt"
fi
if [ ! -f "$BEST_CKPT" ]; then
    # Find the latest checkpoint
    BEST_CKPT=$(ls -t /home/user/checkpoints/gpt2_standard_6l_4h/model_step*.pt 2>/dev/null | head -1)
fi

if [ -f "$BEST_CKPT" ]; then
    echo "[$(date)] Evaluating best model: $BEST_CKPT"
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
    echo "WARNING: No checkpoint found to evaluate"
fi

echo "[$(date)] GPU job complete!"
