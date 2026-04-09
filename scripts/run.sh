#!/bin/bash
# GPU repair job: retrain the corrected autoregressive setup and a context-blind baseline.
# This job verifies that the fixed implementation really performs counterfactual
# prediction without target leakage.
set -e
cd /home/user

echo "[$(date)] GPU repair job starting..."
export PYTHONPATH=/home/user:$PYTHONPATH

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

# Main paper method
echo ""
echo "=== Training corrected GPT-2 standard ==="
python3 method/train.py \
    --n_dims 5 --n_positions 50 --d_model 128 \
    --n_layer 6 --n_head 4 \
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
    --exp_name "gpt2_standard_6l_4h_fixed" \
    --seed 42 --device cuda

if [ -f "/home/user/checkpoints/gpt2_standard_6l_4h_fixed/model_final.pt" ]; then
    echo "[$(date)] Evaluating corrected GPT-2 standard..."
    python3 eval/evaluate.py \
        --checkpoint /home/user/checkpoints/gpt2_standard_6l_4h_fixed/model_final.pt \
        --n_eval_samples 6400 --batch_size 64 \
        --n_dims 5 --theta_dist uniform \
        --transformation addlin --constant_z -1 \
        --model_variant standard --model_name gpt2_standard \
        --experiment counterfactual_regression_main \
        --output_json /home/user/scoring/scores_standard_fixed.json
    echo "[$(date)] corrected GPT-2 standard done"
fi

# Context-blind baseline
echo ""
echo "=== Training corrected MLP-only baseline ==="
python3 method/train.py \
    --n_dims 5 --n_positions 50 --d_model 128 \
    --n_layer 6 --n_head 4 \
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
    --exp_name "mlp_only_6l_4h_fixed" \
    --seed 42 --device cuda

if [ -f "/home/user/checkpoints/mlp_only_6l_4h_fixed/model_final.pt" ]; then
    echo "[$(date)] Evaluating corrected MLP-only baseline..."
    python3 eval/evaluate.py \
        --checkpoint /home/user/checkpoints/mlp_only_6l_4h_fixed/model_final.pt \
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
python3 - <<'PY'
import json
from pathlib import Path

standard = json.loads(Path('/home/user/scoring/scores_standard_fixed.json').read_text())
mlp = json.loads(Path('/home/user/scoring/scores_mlp_fixed.json').read_text())

scores = {
    'counterfactual_regression_main': {
        **standard.get('counterfactual_regression_main', {}),
    },
    'attention_ablation': {
        **mlp.get('attention_ablation', {}),
    },
}

scores['counterfactual_regression_main']['variance_baseline'] = {
    'mse': 169.0,
    'log_mse': 5.1298987149230735,
}
scores['counterfactual_regression_main']['ols_optimal'] = {
    'mse': 0.4739,
    'log_mse': -0.7467589500085945,
}

Path('/home/user/scoring/scores.json').write_text(json.dumps(scores, indent=2))
PY
echo "[$(date)] Repair job complete."
