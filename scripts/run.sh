#!/bin/bash
# GPU smoke job: verify the corrected autoregressive pipeline inside the
# packaged container using the paper's published main linear architecture
# (12 layers, 8 heads, d_model 256), but only for a short step budget.
set -e
cd /home/user

echo "[$(date)] GPU smoke job starting..."
export PYTHONPATH=/home/user:$PYTHONPATH
source /home/user/scripts/python_env.sh
echo "[$(date)] Using Python: ${PYTHON_BIN}"

"${PYTHON_BIN}" -c "import torch; print(f'torch {torch.__version__}, CUDA: {torch.cuda.is_available()}')" || exit 1

# Quick import/data-path smoke test
"${PYTHON_BIN}" -c "
import sys; sys.path.insert(0, '/home/user')
from method.model import build_model
from data.dataset import CounterfactualDataGenerator
model = build_model(n_dims=5, n_positions=50, n_vars=2, d_model=128, n_layer=2, n_head=4, variant='standard')
gen = CounterfactualDataGenerator(embedding_dim=5, batch_size=4, seed=42)
seq, target, z = gen.sample_sequence(n_points=5, block_setup=True, constant_z=3)
pred, loss = model(seq)
print(f'Smoke: input={seq.shape}, pred={pred.shape}, loss={loss.item():.4f} -- PASSED')
"

# Short training run with the paper's main linear-model shape.
echo ""
echo "=== Training short GPT-2 standard smoke run (12L/8H/256d) ==="
"${PYTHON_BIN}" method/train.py \
    --n_dims 5 --n_positions 50 \
    --d_model 256 \
    --n_layer 12 --n_head 8 \
    --variant standard \
    --theta_dist uniform --transformation addlin \
    --constant_z -1 --resid_dropout 0.0 \
    --train_steps 200 --batch_size 16 \
    --learning_rate 0.0001 --weight_decay 0.01 \
    --warmup_steps 20 \
    --eval_every 50 --save_every 200 \
    --log_every 25 \
    --n_eval_samples 256 \
    --output_dir /home/user/checkpoints \
    --exp_name "gpt2_standard_12l_8h_smoke" \
    --seed 42 --device cuda

if [ -f "/home/user/checkpoints/gpt2_standard_12l_8h_smoke/model_final.pt" ]; then
    echo "[$(date)] Evaluating GPT-2 standard smoke checkpoint..."
    "${PYTHON_BIN}" eval/evaluate.py \
        --checkpoint /home/user/checkpoints/gpt2_standard_12l_8h_smoke/model_final.pt \
        --n_eval_samples 512 --batch_size 16 \
        --n_dims 5 --theta_dist uniform \
        --transformation addlin --constant_z -1 \
        --model_variant standard --model_name gpt2_standard_12l_8h_smoke \
        --experiment counterfactual_regression_main \
        --output_json /home/user/tmp/gpt2_standard_12l_8h_smoke_scores.json
    bash /home/user/scripts/evaluate.sh \
        /home/user/tmp/gpt2_standard_12l_8h_smoke_scores.json \
        /home/user/scoring/scores.json
    echo "[$(date)] GPT-2 standard smoke run finished"
fi

echo ""
echo "[$(date)] Smoke job complete."
