#!/bin/bash
# GPU evaluation job: evaluate all checkpoints with standalone eval
set -e
cd /home/user

export PYTHONPATH=/home/user:$PYTHONPATH

echo "[$(date)] GPU evaluation starting..."
echo "torch $(python3 -c 'import torch; print(torch.__version__)')"
echo "CUDA $(python3 -c 'import torch; print(torch.cuda.is_available())')"

# Evaluate the best checkpoint (model_final.pt = step 50k)
CKPT="/home/user/checkpoints/gpt2_standard_8l_1h_zembed/model_final.pt"

echo "Evaluating: $CKPT"
python3 eval/evaluate.py \
    --checkpoint "$CKPT" \
    --n_eval_samples 6400 \
    --batch_size 64 \
    --n_dims 5 \
    --theta_dist uniform \
    --constant_z -1 \
    --model_variant standard \
    --model_type proposed \
    --model_name gpt2_standard \
    --output_json /home/user/scoring/scores.json \
    --seed 42

echo "[$(date)] Evaluation complete!"

# Also evaluate step 10k checkpoint for comparison
echo "Also evaluating step 10k checkpoint..."
python3 eval/evaluate.py \
    --checkpoint "/home/user/checkpoints/gpt2_standard_8l_1h_zembed/model_step10000.pt" \
    --n_eval_samples 6400 \
    --batch_size 64 \
    --n_dims 5 \
    --theta_dist uniform \
    --constant_z -1 \
    --model_variant standard \
    --model_type proposed \
    --model_name gpt2_standard_10k \
    --output_json /home/user/scoring/scores_10k.json \
    --seed 42

echo "[$(date)] Done!"
