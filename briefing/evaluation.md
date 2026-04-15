# Evaluation: In-Context Counterfactual Reasoning

## Protocol

1. **Train a model** on the synthetic counterfactual reasoning task (linear regression with additive noise)
2. **Evaluate** on held-out test sequences (6400 sequences from unseen θ distributions)
3. **Compute MSE** between predicted counterfactual outputs and ground truth counterfactual outputs

## Metrics

| Metric | Description | Direction |
|--------|-------------|-----------|
| `mse` | MSE on counterfactual predictions | lower is better |
| `log_mse` | Log-transformed MSE | lower is better |
| `var_y_cf` | Variance of counterfactual targets | reference |

## Test Set

- 6400 sequences, each with a variable number of in-context examples (2 to 50)
- Generated from unseen θ ~ U([-6, 6]^E) with β|θ ~ N(θ, I)
- Same generation process as training data
- Report mean and std of MSE across all 6400 sequences

## Key Baselines

| Method | Expected MSE | Notes |
|--------|-------------|-------|
| Predict mean | ~169 | Theoretical variance of Y^CF |
| OLS on in-context | ~0.47-0.61 | Optimal achievable (per paper) |
| Random model | ~169 | Should match theoretical variance |

## Success Criteria

A model demonstrating counterfactual reasoning should achieve MSE significantly below the theoretical variance (~169). The paper shows GPT-2 and other Transformers achieve low MSE with sufficient in-context examples.
