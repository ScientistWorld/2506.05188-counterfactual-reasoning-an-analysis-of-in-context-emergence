# Evaluation: In-Context Counterfactual Reasoning

## Protocol

1. **Train a model or estimator** on the synthetic counterfactual reasoning task, or otherwise produce predictions using only the visible prompt
2. **Evaluate** on held-out test sequences (6400 sequences from unseen θ distributions)
3. **Compute MSE** between predicted counterfactual outputs and ground truth counterfactual outputs

## Metrics

| Metric | Description | Direction |
|--------|-------------|-----------|
| `mse` | MSE on counterfactual predictions | lower is better |
| `log_mse` | Log-transformed MSE | lower is better |
| `var_y_cf` | Variance of counterfactual targets | reference |

## Test Set

- 6400 sequences per context-length setting in the default evaluator
- Generated from held-out random seeds using the same benchmark distribution as training
- Same generation process as training data
- Report mean and std of MSE across all 6400 sequences

## Key Baselines

| Method | Expected MSE | Notes |
|--------|-------------|-------|
| Predict mean | ~169 | Theoretical variance of Y^CF |
| OLS on in-context | ~0.47-0.61 | Optimal achievable (per paper) |
| Random model | ~169 | Should match theoretical variance |

## Success Criteria

A successful method should achieve MSE significantly below the constant-mean reference and should remain competitive with the strong prompt-only regression baseline. Improvements should be reported through `scripts/evaluate.sh` so that future methods use the same metric contract.
