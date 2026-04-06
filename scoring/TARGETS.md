# Evaluation Targets

## Primary: counterfactual_regression_main
GPT-2 Transformer achieves low MSE on in-context counterfactual reasoning with 35 in-context examples. Evaluated on synthetic counterfactual regression data (SCM: Y = β·X + U_Y, β|θ ~ N(θ,I), θ ~ U([-6,6]^5)).

- **Metric**: `mse_35_examples` (lower is better)
- **Direction**: Lower MSE is better
- **Reference**: Paper reports MSE ≈ 0.05 at 35 examples (vs theoretical variance Var(Y^CF) = 169)
- **Evaluation**: `eval/evaluate.py --checkpoint <ckpt> --n_eval_samples 6400 --batch_size 64 --n_dims 5 --theta_dist uniform --constant_z 14 --seed 42`

## Primary: counterfactual_regression_convergence
MSE improves as number of in-context examples increases (curriculum learning validation).

- **Metric**: `mse_50_examples` (lower is better, should be lower than mse_35_examples)
- **Direction**: Lower MSE is better with more examples
- **Reference**: Paper MSE ≈ 0.04 at 50 examples

## Constraint: theoretical_baseline
Model must beat the trivial baseline of predicting the mean (Var(Y^CF) = 169).

- **Metric**: `mse_35_examples` must be significantly below 169 (ratio < 0.1 to show genuine learning)
- **Direction**: Ratio to variance should be < 0.1
- **Reference**: Variance baseline MSE = 169

## Ablation: mlp_only_baseline
MLP-only model (no attention) should fail at variance level (MSE ≈ 169), proving attention is necessary.

- **Metric**: `mse_35_examples` for MLP variant should be ≈ 169
- **Direction**: MLP should NOT beat the variance baseline
- **Evaluation**: `eval/evaluate.py --checkpoint <mlp_ckpt> --n_eval_samples 6400 --variant mlp`
