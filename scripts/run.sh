#!/bin/bash
# GPU repair job: retrain the corrected autoregressive setup for a coherent
# paper-aligned ablation slice: full Transformer, attention-only Transformer,
# and MLP-only Transformer, all with 8 layers / 1 head.
set -e
cd /home/user

echo "[$(date)] GPU repair job starting..."
export PYTHONPATH=/home/user:$PYTHONPATH
source /home/user/scripts/python_env.sh
echo "[$(date)] Using Python: ${PYTHON_BIN}"

run_training() {
    local exp_name="$1"
    shift
    local final_ckpt="/home/user/checkpoints/${exp_name}/model_final.pt"
    if [ -f "$final_ckpt" ]; then
        echo "[$(date)] Skipping ${exp_name}; checkpoint already exists."
        return 0
    fi
    "${PYTHON_BIN}" method/train.py "$@"
}

"${PYTHON_BIN}" -c "import torch; print(f'torch {torch.__version__}, CUDA: {torch.cuda.is_available()}')" || exit 1

# Quick smoke test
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

# Main paper method: full Transformer
echo ""
echo "=== Training corrected GPT-2 standard (8L/1H) ==="
run_training "gpt2_standard_8l_1h_fixed" \
    --n_dims 5 --n_positions 50 --d_model 128 \
    --n_layer 8 --n_head 1 \
    --variant standard \
    --theta_dist uniform --transformation addlin \
    --constant_z -1 --resid_dropout 0.0 \
    --train_steps 50000 --batch_size 64 \
    --learning_rate 0.0001 --weight_decay 0.01 \
    --warmup_steps 500 \
    --eval_every 5000 --save_every 10000 \
    --log_every 500 \
    --n_eval_samples 1280 \
    --output_dir /home/user/checkpoints \
    --exp_name "gpt2_standard_8l_1h_fixed" \
    --seed 42 --device cuda

if [ -f "/home/user/checkpoints/gpt2_standard_8l_1h_fixed/model_final.pt" ]; then
    echo "[$(date)] Evaluating corrected GPT-2 standard..."
    "${PYTHON_BIN}" eval/evaluate.py \
        --checkpoint /home/user/checkpoints/gpt2_standard_8l_1h_fixed/model_final.pt \
        --n_eval_samples 6400 --batch_size 64 \
        --n_dims 5 --theta_dist uniform \
        --transformation addlin --constant_z -1 \
        --model_variant standard --model_name gpt2_standard \
        --experiment counterfactual_regression_main \
        --output_json /home/user/scoring/scores_standard_fixed.json
    echo "[$(date)] corrected GPT-2 standard done"
fi

# Attention-only ablation
echo ""
echo "=== Training corrected AO baseline (8L/1H) ==="
run_training "ao_8l_1h_fixed" \
    --n_dims 5 --n_positions 50 --d_model 128 \
    --n_layer 8 --n_head 1 \
    --variant ao \
    --theta_dist uniform --transformation addlin \
    --constant_z -1 --resid_dropout 0.0 \
    --train_steps 50000 --batch_size 64 \
    --learning_rate 0.0001 --weight_decay 0.01 \
    --warmup_steps 500 \
    --eval_every 5000 --save_every 10000 \
    --log_every 500 \
    --n_eval_samples 1280 \
    --output_dir /home/user/checkpoints \
    --exp_name "ao_8l_1h_fixed" \
    --seed 42 --device cuda

if [ -f "/home/user/checkpoints/ao_8l_1h_fixed/model_final.pt" ]; then
    echo "[$(date)] Evaluating corrected AO baseline..."
    "${PYTHON_BIN}" eval/evaluate.py \
        --checkpoint /home/user/checkpoints/ao_8l_1h_fixed/model_final.pt \
        --n_eval_samples 6400 --batch_size 64 \
        --n_dims 5 --theta_dist uniform \
        --transformation addlin --constant_z -1 \
        --model_variant ao --model_name ao_8layer_1head \
        --experiment attention_ablation \
        --output_json /home/user/scoring/scores_ao_fixed.json
    echo "[$(date)] corrected AO baseline done"
fi

# Context-blind baseline
echo ""
echo "=== Training corrected MLP-only baseline (8L/1H) ==="
run_training "mlp_only_8l_1h_fixed" \
    --n_dims 5 --n_positions 50 --d_model 128 \
    --n_layer 8 --n_head 1 \
    --variant mlp \
    --theta_dist uniform --transformation addlin \
    --constant_z -1 --resid_dropout 0.0 \
    --train_steps 50000 --batch_size 64 \
    --learning_rate 0.0001 --weight_decay 0.01 \
    --warmup_steps 500 \
    --eval_every 5000 --save_every 10000 \
    --log_every 500 \
    --n_eval_samples 1280 \
    --output_dir /home/user/checkpoints \
    --exp_name "mlp_only_8l_1h_fixed" \
    --seed 42 --device cuda

if [ -f "/home/user/checkpoints/mlp_only_8l_1h_fixed/model_final.pt" ]; then
    echo "[$(date)] Evaluating corrected MLP-only baseline..."
    "${PYTHON_BIN}" eval/evaluate.py \
        --checkpoint /home/user/checkpoints/mlp_only_8l_1h_fixed/model_final.pt \
        --n_eval_samples 6400 --batch_size 64 \
        --n_dims 5 --theta_dist uniform \
        --transformation addlin --constant_z -1 \
        --model_variant mlp --model_name mlp_only \
        --experiment attention_ablation \
        --output_json /home/user/scoring/scores_mlp_fixed.json
    echo "[$(date)] corrected MLP-only baseline done"
fi

echo ""
echo "[$(date)] Consolidating repaired scores..."
bash /home/user/scripts/evaluate.sh
echo "[$(date)] Repair job complete."
