# Evaluation Targets

## Primary: counterfactual_regression_main
GPT-2 Transformer achieves low MSE on in-context counterfactual reasoning. Evaluated at 35 in-context examples on synthetic counterfactual regression data (SCM: Y = β·X + U_Y, β|θ ~ N(θ,I), θ ~ U([-6,6]^5), constant z=14).

- **Metric**: `mse` at n_points=35 (lower is better)
- **Reference**: Paper reports MSE ≈ 0.05 (vs theoretical variance Var(Y^CF) = 169)
- **Direction**: Lower MSE is better; must significantly beat variance baseline (169)
- **Evaluation**: `eval/evaluate.py --checkpoint <ckpt> --n_eval_samples 6400 --batch_size 64 --n_dims 5 --theta_dist uniform --constant_z 14 --seed 42`

## Secondary: attention_ablation
MLP-only model (no attention) should fail at variance level, proving attention is necessary.

- **Metric**: `mse` for MLP variant at n_points=35 (should be ≈ 169)
- **Direction**: MLP should NOT beat the variance baseline
- **Evaluation**: `eval/evaluate.py --checkpoint <mlp_ckpt> --model_variant mlp`

## Secondary: depth_comparison
Model depth matters — more layers lead to lower MSE.

- **Metric**: `mse` at n_points=35 for different depth configurations
- **Reference**: Paper reports full 8-layer 1-head MSE=0.04, full 1-layer 8-head MSE=0.15
- **Direction**: Deeper models (more layers, fewer heads) perform better

## Tertiary: nonlinear_extensions
GPT-2 Transformers extend to non-linear functions (tanh, sigmoid, multiplicative noise).

- **Metric**: `mse` for non-linear transformations
- **Reference**: Paper MSE 10-60x below empirical variance for tanh/sigmoid/multiplicative
